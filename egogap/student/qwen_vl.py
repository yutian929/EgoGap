"""Frozen Qwen3.5-0.8B with a per-cell relevance head. No text generation."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .preprocessing import preprocess

DEFAULT_DIR = Path("cache/student/Qwen3.5-0.8B")
PROMPT = (
    "Task: {task}\nIdentify the regions needed to perform this task.\n"
    "<|vision_start|><|image_pad|><|vision_end|>"
)
WIDTH = 1024


def load_base(path, device):
    """Only the selected Qwen backend needs a local multimodal model."""
    if not path.is_dir():
        raise FileNotFoundError(f"Set student.qwen_vl.model_dir to Qwen3.5-0.8B weights: {path}")
    try:
        from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5Model
    except ImportError as exc:
        raise ImportError(
            "Qwen3.5 Student requires transformers with Qwen3_5Model (5.25.1 tested)"
        ) from exc

    cfg = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    vis = cfg.vision_config
    if (
        vis.patch_size,
        vis.spatial_merge_size,
        vis.out_hidden_size,
        cfg.text_config.hidden_size,
    ) != (16, 2, WIDTH, WIDTH):
        raise ValueError(f"Expected a Qwen3.5-0.8B multimodal checkpoint at {path}")
    dtype = torch.float32
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3_5Model.from_pretrained(
        path, config=cfg, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    )
    return model, processor


def build(settings, grid, *, pretrained):
    # Student checkpoints contain the trained head. The base is always read locally.
    path = settings.qwen_vl.model_dir or DEFAULT_DIR
    model, processor = load_base(path, torch.device(settings.device))
    return QwenVL(grid, model, processor, settings.preprocessing, settings.sigma)


class GridHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(2 * WIDTH, 64)
        self.readout = nn.Sequential(
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, features, text=None):
        # The language model has already conditioned every image token on the task.
        x = self.project(features.float()).movedim(-1, 1)
        return self.readout(x).squeeze(1).sigmoid()


class QwenVL(nn.Module):
    def __init__(self, grid, model, processor, preprocessing, sigma):
        super().__init__()
        self.grid = tuple(grid)
        self.preprocessing = preprocessing
        self.sigma = sigma
        self.backbone = model.requires_grad_(False).eval()
        self.processor = processor
        self.head = GridHead()

    @property
    def checkpoint_module(self):
        return self.head

    def train(self, mode=True):
        # Never enter Transformers training mode, even briefly. That can load
        # training-only kernels for a backbone we only ever use for inference.
        self.head.train(mode)
        self.training = mode
        return self

    @torch.no_grad()
    def features(self, rgb, instruction):
        """One merged visual token and one task-conditioned state per Teacher cell."""
        if not instruction.strip() or "<|" in instruction:
            raise ValueError("Expected a nonempty plain-text instruction without special tokens")
        rows, cols = self.grid
        count = len(rgb)
        # 16-pixel patches merge 2x2. Disable processor resizing to preserve this grid.
        pixels = F.interpolate(
            rgb, (32 * rows, 32 * cols), mode="bilinear", align_corners=False, antialias=True
        )
        inputs = self.processor(
            images=pixels,
            text=[PROMPT.format(task=instruction)] * count,
            do_resize=False,
            do_rescale=False,
            return_tensors="pt",
        ).to(rgb.device)
        sizes = inputs["image_grid_thw"]
        expected = sizes.new_tensor([1, 2 * rows, 2 * cols]).expand(count, 3)
        mask = inputs["input_ids"] == self.backbone.config.image_token_id
        if not torch.equal(sizes, expected) or not (mask.sum(1) == rows * cols).all():
            raise ValueError("Qwen image tokens do not match the Student grid")
        result = self.backbone(**inputs, use_cache=False, return_dict=True)
        visual = torch.stack(result.image_outputs.pooler_output)
        if visual.shape != (count, rows * cols, WIDTH):
            raise ValueError("Unexpected merged Qwen visual token shape")
        conditioned = result.last_hidden_state[mask].reshape_as(visual)
        maps = [F.layer_norm(t.float(), (WIDTH,)).to(visual.dtype) for t in (visual, conditioned)]
        return torch.cat(maps, dim=-1).view(count, rows, cols, 2 * WIDTH)

    def forward(self, rgb, instruction):
        scores = self.head(self.features(rgb, instruction))
        return preprocess(rgb, scores, preprocessing=self.preprocessing, sigma=self.sigma)
