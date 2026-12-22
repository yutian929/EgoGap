"""Teacher configuration, prompt and checkpoint compatibility without GPU libraries."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import yaml

from egogap import Config, EgoGap, load_config
from egogap.session import initialize, verify_resume
from egogap.teacher import HindsightTeacher, model_info
from egogap.video import Video, sha256
from egogap.writer import write_json


class TestModels(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ, EGOGAP_TEACHER_MODEL=""))
        self.enterContext(patch("egogap.config.sys.prefix", str(self.root)))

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
        self.assertEqual(set(raw), {"teacher", "student", "visualization", "output", "logging"})
        self.assertEqual(raw["teacher"]["model"], "qwen32b")
        self.assertEqual(raw["student"]["model"], "evp")
        self.assertEqual(raw["teacher"]["inference"]["batch_size"], 3)
        self.assertEqual(raw["student"]["train"]["batch_size"], 7)
        self.assertEqual(load_config(path), cfg)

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
        for key, folder, fraction in [
            ("qwen8b", "Qwen3-VL-8B-Instruct", 0.88),
            ("qwen32b", "Qwen3-VL-32B-Instruct", 0.94),
            ("rynn9b", "RynnBrain1.1-9B", 0.8),
        ]:
            with self.subTest(model=key):
                installed = self.root / "share" / "egogap" / folder
                installed.mkdir(parents=True)
                file = self.root / f"{key}.yaml"
                file.write_text(f"teacher:\n  model: {key}\n")
                cfg = load_config(file)
                self.assertEqual(cfg.teacher.model_path, installed)
                self.assertEqual(cfg.teacher.memory_fraction, fraction)
                self.assertEqual(load_config(cfg.save(self.root / f"{key}-saved.yaml")), cfg)
                with EgoGap(model=key) as teacher:
                    self.assertEqual(teacher.config, cfg.teacher)
        with EgoGap(model=self.root / "rynn9b") as teacher:
            self.assertEqual(teacher.config.model_path, self.root / "rynn9b")

    def test_default_teacher_is_rynnbrain(self):
        example = Path(__file__).resolve().parents[1] / "examples/robotwin.yaml"
        for config, budget in ((None, 0.8), (example, 0.8)):
            with self.subTest(config=config), EgoGap(config=config) as teacher:
                self.assertEqual(teacher.config.model_path.name, "RynnBrain1.1-9B")
                self.assertEqual(teacher.config.memory_fraction, budget)
        with patch.dict(os.environ, EGOGAP_TEACHER_MODEL="qwen8b"):
            self.assertEqual(load_config(example).teacher.model_path.name, "Qwen3-VL-8B-Instruct")

    def test_override_priority_and_budget(self):
        with patch.dict(os.environ, EGOGAP_TEACHER_MODEL="rynn9b"):
            self.assertEqual(load_config().teacher.model_path.name, "RynnBrain1.1-9B")
            cfg = load_config({"teacher": {"model": "qwen8b"}})
            self.assertEqual(cfg.teacher.model_path.name, "Qwen3-VL-8B-Instruct")
            with EgoGap(config=cfg, model="qwen32b") as teacher:
                self.assertEqual(teacher.config.model_path.name, "Qwen3-VL-32B-Instruct")
                self.assertEqual(teacher.config.memory_fraction, 0.94)
            cfg.teacher.model = "qwen32b"
            self.assertEqual(cfg.teacher.memory_fraction, 0.94)
            cfg.teacher.gpu_memory_utilization = 0.81
            with EgoGap(config=cfg, model="rynn9b") as teacher:
                self.assertEqual(teacher.config.memory_fraction, 0.81)
            for invalid in (0, 1.1, "bad", {"rynn9b": 0}, {"unknown": 0.5}):
                with self.assertRaises(ValueError):
                    load_config({"teacher": {"gpu_memory_utilization": invalid}})

    def test_robotwin_budgets_and_sampling_are_independent(self):
        example = Path(__file__).resolve().parents[1] / "examples/robotwin.yaml"
        cfg = load_config(example)
        for key, fraction in (("qwen8b", 0.36), ("qwen32b", 0.94), ("rynn9b", 0.8)):
            with self.subTest(model=key), EgoGap(model=key, config=cfg) as teacher:
                self.assertEqual(teacher.config.memory_fraction, fraction)
                self.assertEqual(teacher.config.context.sampling, "three_signal")
                self.assertEqual(teacher.config.context.num_frames, 8)
        custom = load_config(example, {"teacher": {"gpu_memory_utilization": {"rynn9b": 0.52}}})
        self.assertEqual(custom.teacher.memory_fraction, 0.52)
        custom.teacher.model = "qwen8b"
        self.assertEqual(custom.teacher.memory_fraction, 0.36)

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
