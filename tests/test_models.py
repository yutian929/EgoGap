"""Teacher configuration, prompt and checkpoint compatibility without GPU libraries."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import yaml

from egogap import Config, Teacher, load_config
from egogap.teacher import HindsightTeacher, model_info
from egogap.teacher.session import initialize, verify_resume
from egogap.video import Video, sha256
from egogap.writer import write_json


class TestModels(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ, EGOGAP_TEACHER_MODEL=""))
        self.enterContext(patch("egogap.config.sys.prefix", str(self.root)))

    def test_public_roles_and_backward_compatibility(self):
        from egogap import EgoGap, Student
        from egogap.student import Student as StudentAPI
        from egogap.teacher import Teacher as TeacherAPI

        self.assertIs(Teacher, TeacherAPI)
        self.assertIs(Student, StudentAPI)
        self.assertIs(EgoGap, Teacher)
        with patch.dict(os.environ, EGOGAP_STUDENT_MODEL="not_installed"):
            with EgoGap(gpu=0) as teacher:
                self.assertEqual(teacher.config.gpu, "0")
            with self.assertRaisesRegex(ValueError, "student.model"):
                load_config()
        with self.assertRaisesRegex(ValueError, "extra_forbidden"):
            Teacher(config={"studnet": {}})
        with self.assertRaises(ValueError):
            Teacher(config={"end_effector": {"preprocessing": "unknown"}})

    def test_separate_teacher_student_config(self):
        cfg = load_config({"teacher": {"model": "qwen8b"}, "student": {"model": "evp"}})
        self.assertEqual(cfg.teacher.model, "qwen8b")
        self.assertEqual(cfg.student.model, "evp")
        cfg.teacher.model = "qwen32b"
        cfg.teacher.inference.batch_size = 3
        cfg.student.train.batch_size = 7
        self.assertEqual(cfg.teacher.model_path.name, "Qwen3-VL-32B-Instruct")
        path = cfg.save(self.root / "namespaced.yaml")
        raw = yaml.safe_load(path.read_text())
        self.assertEqual(set(raw), {"teacher", "student", "visualization", "end_effector"})
        self.assertEqual(raw["end_effector"], {"preprocessing": "none", "margin_px": 0})
        self.assertEqual(raw["teacher"]["model"], "qwen32b")
        self.assertEqual(raw["student"]["model"], "evp")
        self.assertEqual(raw["teacher"]["inference"]["batch_size"], 3)
        self.assertEqual(raw["student"]["train"]["batch_size"], 7)
        self.assertEqual(load_config(path), cfg)

    def test_compact_defaults_and_optional_settings(self):
        cfg = load_config()
        path = cfg.save(self.root / "default.yaml")
        default = Path(__file__).resolve().parents[1] / "egogap/configs/default.yaml"
        self.assertEqual(yaml.safe_load(path.read_text()), yaml.safe_load(default.read_text()))
        self.assertFalse(cfg.visualization.enabled)
        self.assertFalse(cfg.output.save_rgb)
        self.assertFalse(cfg.output.save_raw_logprobs)
        self.assertTrue(cfg.output.save_probabilities)
        cfg.output.save_rgb = True
        cfg.student.train.seed = 10
        cfg.teacher.grid.box.width = 2
        user = cfg.save(self.root / "user.yaml")
        self.assertEqual(load_config(user), cfg)
        self.assertEqual(yaml.safe_load(user.read_text())["output"], {"save_rgb": True})

    def test_removed_fields_are_rejected(self):
        for overrides in (
            {"output": {"root": "old"}},
            {"teacher": {"inference": {"temperature": 0}}},
            {"teacher": {"inference": {"max_tokens": 1}}},
            {"teacher": {"annotation": {"start_frame": 1}}},
            {"teacher": {"annotation": {"end_frame": 4}}},
            {"teacher": {"annotation": {"frames": [0]}}},
            {"teacher": {"context": {"frame_indices": [0]}}},
        ):
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, "extra_forbidden"),
            ):
                load_config(overrides)

    def test_reject_flat_config_and_old_snapshots(self):
        for key in ("model", "context", "annotation", "grid", "inference", "scoring"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "extra_forbidden"):
                load_config({key: {}})
        for invalid in ({"path": "rynn9b"}, {"model": {"path": "rynn9b"}}, {"model": ""}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_config({"teacher": invalid})
        (self.root / "config.yaml").write_text("model: {path: rynn9b}\n")
        with self.assertRaises(ValueError):
            Config.from_run(self.root)

    def test_named_models_and_explicit_paths(self):
        for key, folder in [
            ("qwen8b", "Qwen3-VL-8B-Instruct"),
            ("qwen32b", "Qwen3-VL-32B-Instruct"),
            ("rynn9b", "RynnBrain1.1-9B"),
        ]:
            with self.subTest(model=key):
                installed = self.root / "share" / "egogap" / folder
                installed.mkdir(parents=True)
                file = self.root / f"{key}.yaml"
                file.write_text(f"teacher:\n  model: {key}\n")
                cfg = load_config(file)
                self.assertEqual(cfg.teacher.model_path, installed)
                self.assertEqual(cfg.teacher.gpu_memory_utilization, 0.8)
                self.assertEqual(load_config(cfg.save(self.root / f"{key}-saved.yaml")), cfg)
                with Teacher(model=key) as teacher:
                    self.assertEqual(teacher.config, cfg.teacher)
        with Teacher(model=self.root / "rynn9b") as teacher:
            self.assertEqual(teacher.config.model_path, self.root / "rynn9b")

    def test_default_teacher_is_rynnbrain(self):
        example = Path(__file__).resolve().parents[1] / "examples/robotwin.yaml"
        for config in (None, example):
            with self.subTest(config=config), Teacher(config=config) as teacher:
                self.assertEqual(teacher.config.model_path.name, "RynnBrain1.1-9B")
                self.assertEqual(teacher.config.gpu_memory_utilization, 0.8)
        with patch.dict(os.environ, EGOGAP_TEACHER_MODEL="qwen8b"):
            self.assertEqual(load_config(example).teacher.model_path.name, "Qwen3-VL-8B-Instruct")

    def test_override_priority_and_budget(self):
        with patch.dict(os.environ, EGOGAP_TEACHER_MODEL="rynn9b"):
            self.assertEqual(load_config().teacher.model_path.name, "RynnBrain1.1-9B")
            cfg = load_config({"teacher": {"model": "qwen8b"}})
            self.assertEqual(cfg.teacher.model_path.name, "Qwen3-VL-8B-Instruct")
            with Teacher(config=cfg, model="qwen32b") as teacher:
                self.assertEqual(teacher.config.model_path.name, "Qwen3-VL-32B-Instruct")
                self.assertEqual(teacher.config.gpu_memory_utilization, 0.8)
            cfg.teacher.model = "qwen32b"
            self.assertEqual(cfg.teacher.gpu_memory_utilization, 0.8)
            cfg.teacher.gpu_memory_utilization = 0.81
            with Teacher(config=cfg, model="rynn9b") as teacher:
                self.assertEqual(teacher.config.gpu_memory_utilization, 0.81)
            for invalid in (0, 1.1, True, "bad", {"rynn9b": 0.8}, {"unknown": 0.5}):
                with self.assertRaises(ValueError):
                    load_config({"teacher": {"gpu_memory_utilization": invalid}})

    def test_robotwin_uses_one_budget_for_every_model(self):
        example = Path(__file__).resolve().parents[1] / "examples/robotwin.yaml"
        cfg = load_config(example, {"teacher": {"gpu_memory_utilization": 0.52}})
        for key in ("qwen8b", "qwen32b", "rynn9b"):
            with self.subTest(model=key), Teacher(model=key, config=cfg) as teacher:
                self.assertEqual(teacher.config.gpu_memory_utilization, 0.52)
                self.assertEqual(teacher.config.context.sampling, "three_signal")
                self.assertEqual(teacher.config.context.num_frames, 8)

    def test_engine_receives_budget_and_one_token_protocol(self):
        transformers, vllm = Mock(), Mock()
        processor = transformers.AutoProcessor.from_pretrained.return_value
        processor.tokenizer.encode.side_effect = [[11], [22]]
        cfg = load_config({"teacher": {"gpu_memory_utilization": 0.71, "max_num_seqs": 32}})
        with patch.dict("sys.modules", {"transformers": transformers, "vllm": vllm}):
            HindsightTeacher(cfg)
        options = vllm.LLM.call_args.kwargs
        self.assertEqual(options["gpu_memory_utilization"], 0.71)
        self.assertEqual(options["max_num_seqs"], 32)
        self.assertEqual(options["max_num_batched_tokens"], 4096)
        self.assertTrue(options["enable_prefix_caching"])
        first, retry = vllm.SamplingParams.call_args_list
        self.assertEqual(first.kwargs, {"temperature": 0.0, "max_tokens": 1, "logprobs": 20})
        self.assertEqual(retry.kwargs["logprob_token_ids"], [11, 22])

    def test_scheduler_limits(self):
        limits = {"max_num_seqs": 32, "max_num_batched_tokens": 8192}
        cfg = load_config({"teacher": limits})
        self.assertEqual(cfg.teacher.max_num_seqs, 32)
        self.assertEqual(cfg.teacher.max_num_batched_tokens, 8192)
        self.assertEqual(load_config(cfg.save(self.root / "limits.yaml")), cfg)
        for key in limits:
            for invalid in (0, -1, 1.5):
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    load_config({"teacher": {key: invalid}})

    def test_combined_processor_geometry_and_resume(self):
        processor = self.root / "processor_config.json"
        info = {"patch_size": 16, "merge_size": 2}
        vision = {"patch_size": 16, "spatial_merge_size": 2}
        write_json(self.root / "config.json", {"vision_config": vision, "model_type": "qwen3_5"})
        write_json(processor, {"image_processor": info})
        self.assertEqual(model_info(self.root), {"patch": 16, "merge": 2, "factor": 32})
        cfg = load_config({"teacher": {"model": self.root}, "visualization": {"enabled": False}})
        run = self.root / "run"
        run.mkdir()
        video = Video.snapshot(run, np.zeros((2, 180, 320, 3), np.uint8), 20)
        meta = initialize(run, cfg, video, "Pick up the cap.")
        self.assertEqual(meta["model"]["processor_sha256"], sha256(processor))
        self.assertEqual(verify_resume(run, Config.from_run(run)), meta)
        write_json(processor, {"image_processor": {**info, "merge_size": 4}})
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_resume(run, cfg)
        with self.assertRaisesRegex(ValueError, "geometry"):
            model_info(self.root)

    def test_first_token_is_the_answer(self):
        teacher = HindsightTeacher.__new__(HindsightTeacher)
        for template in ("qwen3-vl", "{% if enable_thinking %}...{% endif %}"):
            teacher.processor = Mock(chat_template=template)
            messages = [{"role": "user", "content": "Pick up."}]
            teacher.prepare((np.zeros((2, 32, 32, 3), np.uint8), {}), messages)
            options = {} if template == "qwen3-vl" else {"enable_thinking": False}
            teacher.processor.apply_chat_template.assert_called_once_with(
                messages, tokenize=False, add_generation_prompt=True, **options
            )
