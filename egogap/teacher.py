"""Qwen3-VL backend. Only workers import the GPU libraries."""

import hashlib
import json
from pathlib import Path

from .config import PACKAGE
from .scoring import extract


def model_info(path):
    processor = json.loads((Path(path) / "preprocessor_config.json").read_text())
    vision = json.loads((Path(path) / "config.json").read_text())["vision_config"]
    patch, merge = vision["patch_size"], vision["spatial_merge_size"]
    if (patch, merge) != (processor["patch_size"], processor["merge_size"]):
        raise ValueError("Model and processor geometry do not match")
    return {"patch": patch, "merge": merge, "factor": patch * merge}


def build_messages(instruction, grid):
    def read(name):
        return (PACKAGE / "prompts" / f"{name}.txt").read_text().strip()

    def text(value):
        return {"type": "text", "text": value}

    color = grid.cfg.box.color_description
    task, tail = read("query").split("{video}")
    rubric, tail = tail.split("{rubric}")
    query, reply = tail.split("{image}")
    content = [
        text(task.format(instruction=instruction)),
        {"type": "video"},
        text(rubric + read("rubric").format(box_color=color) + "\n"),
        text(query.strip().format(cols=grid.cfg.cols, rows=grid.cfg.rows, box_color=color)),
        {"type": "image"},
        text(reply.strip()),
    ]
    return [{"role": "system", "content": read("system")}, {"role": "user", "content": content}]


class HindsightTeacher:
    def __init__(self, cfg):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.cfg = cfg
        m, inf = cfg.model, cfg.inference
        self.processor = AutoProcessor.from_pretrained(str(m.path), local_files_only=True)
        ids = [
            self.processor.tokenizer.encode(ch, add_special_tokens=False)
            for ch in cfg.scoring.levels
        ]
        if any(len(t) != 1 for t in ids) or len({t[0] for t in ids}) != len(cfg.scoring.levels):
            raise ValueError("Each scoring level must map to a distinct single token")
        self.letter_ids = dict(zip(cfg.scoring.levels, (t[0] for t in ids), strict=True))
        self.engine = LLM(
            model=str(m.path),
            dtype=m.dtype,
            gpu_memory_utilization=m.gpu_memory_utilization,
            max_model_len=m.max_model_len,
            enable_prefix_caching=m.prefix_caching,
            limit_mm_per_prompt={"image": 1, "video": 1},
            mm_processor_cache_gb=4,
            max_logprobs=20,
            disable_log_stats=True,
        )
        opts = {"temperature": inf.temperature, "max_tokens": inf.max_tokens}
        self.sampling = SamplingParams(**opts, logprobs=inf.logprobs)
        # On retry ask vLLM for the configured token IDs, without masking the vocabulary.
        self.retry = SamplingParams(**opts, logprob_token_ids=list(self.letter_ids.values()))

    def prepare(self, context, messages):
        self.context = context
        data, metadata = context
        digest = hashlib.sha256(data)
        digest.update(json.dumps(metadata, sort_keys=True).encode())
        self.video_id = digest.hexdigest()
        self.prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _generate(self, images, sampling):
        requests = [
            {
                "prompt": self.prompt,
                "multi_modal_data": {"image": im, "video": self.context},
                "multi_modal_uuids": {"video": [self.video_id], "image": [None]},
            }
            for im in images
        ]
        outputs = self.engine.generate(requests, sampling, use_tqdm=False)
        if len(outputs) != len(images):
            raise RuntimeError(f"Expected {len(images)} responses, got {len(outputs)}")
        return [extract(out, self.letter_ids, self.cfg) for out in outputs]

    def predict(self, images):
        size = self.cfg.inference.batch_size
        results = []
        for start in range(0, len(images), size):
            batch = images[start : start + size]
            answers = self._generate(batch, self.sampling)
            histories = [[] for _ in answers]
            for _ in range(self.cfg.scoring.max_retries):
                bad = [i for i, a in enumerate(answers) if not a["valid"]]
                if not bad:
                    break
                retries = self._generate([batch[i] for i in bad], self.retry)
                for i, answer in zip(bad, retries, strict=True):
                    histories[i].append(answers[i])
                    answers[i] = answer
            for answer, history in zip(answers, histories, strict=True):
                answer["retries"] = len(history)
                if history:
                    answer["previous_attempts"] = history
            results.extend(answers)
        return results
