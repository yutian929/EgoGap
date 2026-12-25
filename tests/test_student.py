"""Student regression tests. No model downloads, GPU, or vLLM are required."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from test_api import fake_submit

from egogap import Config, Student, Teacher, load_config
from egogap.student.data import Episode
from egogap.student.registry import MODELS
from egogap.teacher.session import verify_resume
from egogap.visualization.video import mp4
from egogap.writer import write_json


class TestStudentConfig(unittest.TestCase):
    def test_config_and_validation(self):
        cfg = load_config({"student": {"device": "cpu", "train": {"epochs": 2}}})
        self.assertEqual(cfg.student.model, "evp")
        self.assertEqual(cfg.student.preprocessing, "dilate")
        self.assertEqual(cfg.student.train.epochs, 2)
        self.assertEqual(cfg.student.train.batch_size, 24)
        self.assertEqual(set(MODELS), {"evp", "qwen-vl-0.8b"})
        with TemporaryDirectory() as tmp:
            path = cfg.save(Path(tmp) / "student.yaml")
            self.assertEqual(cfg, load_config(path))
            cfg.student.model = "qwen-vl-0.8b"
            cfg.student.qwen_vl.model_dir = Path(tmp)
            self.assertEqual(cfg, load_config(cfg.save(Path(tmp) / "qwen.yaml")))
        for change in [
            {"model": "unknown"},
            {"preprocessing": "unknown"},
            {"device": "cuda:-1"},
            {"train": {"epochs": 0}},
            {"train": {"batch_size": 0}},
            {"sigma": float("nan")},
            {"evp": {"backbon": "typo"}},
            {"qwen_vl": {"model_di": "typo"}},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_config({"student": change})


class TeacherFixtures(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        write_json(self.root / "preprocessor_config.json", {"patch_size": 16, "merge_size": 2})
        write_json(
            self.root / "config.json",
            {"vision_config": {"patch_size": 16, "spatial_merge_size": 2}},
        )
        self.enterContext(patch("egogap.teacher.parallel.gpu_memory", return_value={}))
        self.enterContext(
            patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
        )
        cfg = {
            "teacher": {"model": self.root, "grid": {"cols": 4, "rows": 3}},
            "visualization": {"enabled": False},
            "logging": {"progress_bar": False},
            "output": {"save_rgb": False},
        }
        self.teacher = self.enterContext(Teacher(config=cfg))
        self.rgb = np.random.default_rng(123).integers(0, 256, (5, 96, 128, 3), dtype=np.uint8)

    def label(self, name, task="Pick up."):
        return self.teacher.annotate(
            self.rgb, task, fps=25, target_frames=[1, 4], output=self.root / name
        )


class TestTeacherData(TeacherFixtures):
    def test_sparse_alignment_and_resume(self):
        result = self.label("demo")
        cfg = Config.from_run(result.path)
        self.assertNotIn("student:", (result.path / "config.yaml").read_text())
        verify_resume(result.path, cfg)
        override = load_config(cfg, {"student": {"train": {"epochs": 3}}})
        verify_resume(result.path, override)
        item = Episode.load(result.path)
        rgb, scores, valid = next(item.batches(3))
        np.testing.assert_array_equal(rgb, self.rgb[[1, 4]])
        np.testing.assert_array_equal(scores, result.relevance)
        self.assertTrue(np.isnan(scores[~valid]).all())
        self.assertTrue((~valid).any())
        result.frame_indices[0] = 0
        with self.assertRaisesRegex(ValueError, "frame_indices"):
            Episode.load(result)
        (result.path / "input.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source changed"):
            Episode.load(result.path)

    def test_video_source(self):
        video = self.root / "video.mp4"
        with mp4(video, (128, 96), 25) as encode:
            for frame in self.rgb:
                encode(Image.fromarray(frame))
        result = self.teacher.annotate(video, "Pick up.", target_frames=[1, 3])
        episode = Episode.load(result)
        frames = [batch[0][0] for batch in episode.batches(1)]
        original = [np.asarray(rgb) for _, rgb in episode.video.frames([1, 3])]
        np.testing.assert_array_equal(frames, original)


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "install egogap[student]")
class TestStudent(TeacherFixtures):
    def setUp(self):
        super().setUp()
        import torch

        self.torch = torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.path = self.root / "model.pt"
        self.config = {"student": {"device": "cpu", "train": {"epochs": 2, "batch_size": 2}}}

    def test_student_ignores_unrelated_teacher_options(self):
        cfg = {"teacher": {"gpu": "bad"}, "student": {"device": "cpu"}}
        with Student(config=cfg) as student:
            self.assertEqual(student.config.device, "cpu")
        with self.assertRaises(ValueError):
            load_config(cfg)
        with self.assertRaisesRegex(ValueError, "extra_forbidden"):
            Student(config={"teachre": {}})

    def test_dilated_black(self):
        from egogap.student.evp import dilated_black

        torch = self.torch
        rgb = torch.rand(4, 3, 10, 18)
        scores = torch.full((4, 5, 6), 0.499)
        scores[0, 2, 3] = 0.5
        scores[1, 0, 0] = 0.9
        scores[3] = 1.0
        # Each cell covers 2 rows and 3 columns of pixels.
        expected = torch.zeros_like(rgb)
        expected[0, :, 2:8, 6:15] = rgb[0, :, 2:8, 6:15]
        expected[1, :, :4, :6] = rgb[1, :, :4, :6]
        expected[3] = rgb[3]
        self.assertTrue(torch.equal(dilated_black(rgb, scores), expected))

    def test_distill_and_reload(self):
        from torchvision.models import resnet18

        torch = self.torch
        weights = self.root / "backbone.pth"
        backbone = resnet18(weights=None)
        torch.save(backbone.state_dict(), weights)
        self.config["student"]["evp"] = {"backbone": weights}
        train = self.label("train")
        dev = self.label("dev")
        with (
            patch(
                "egogap.student.evp.encode_prompts", return_value={"Pick up.": torch.ones(512)}
            ) as encode,
            Student(config=self.config) as student,
        ):
            self.assertEqual(student.config.model, "evp")
            self.assertEqual(student.config.train.batch_size, 2)
            metrics = student.fit([train], validation=dev.path, output=self.path)
            encode.assert_called_once()
            self.assertEqual(student.grid, (3, 4))
            self.assertEqual(metrics["trainable"], 113089)
            self.assertEqual(metrics["train_frames"], 2)
            self.assertEqual(metrics["validation_frames"], 2)
            errors = [row["validation"]["mse"] for row in metrics["history"]]
            self.assertTrue(np.isfinite(errors).all())
            self.assertEqual(metrics["selected_epoch"], np.argmin(errors) + 1)
            before = student.predict(self.rgb[0])
            with self.assertRaises(FileExistsError):
                student.save(self.path)
        state = torch.load(self.path, weights_only=True, map_location="cpu")
        self.assertEqual(state["model"], "evp")
        torch.testing.assert_close(state["weights"]["stages.0.0.weight"], backbone.conv1.weight)
        torch.testing.assert_close(
            state["weights"]["stages.0.1.running_mean"], backbone.bn1.running_mean
        )
        weights.unlink()
        with Student(checkpoint=self.path, device="cpu") as loaded:
            self.assertEqual(loaded.metrics, metrics)
            after = loaded.predict(Image.fromarray(self.rgb[0]), "Pick up.")
            np.testing.assert_array_equal(before.rgb, after.rgb)
            np.testing.assert_array_equal(before.relevance, after.relevance)
            self.assertEqual(after.rgb.dtype, np.uint8)
            self.assertEqual(after.relevance.shape, (3, 4))
            self.assertTrue(((after.relevance >= 0) & (after.relevance <= 1)).all())
            batch = loaded.predict(self.rgb[::-1], batch_size=2)
            self.assertEqual(batch.relevance.shape, (5, 3, 4))
            # Batched and single-image convolution kernels can round differently.
            np.testing.assert_allclose(batch.relevance[-1], after.relevance, atol=1e-6)
            x = torch.from_numpy(self.rgb).permute(0, 3, 1, 2).float() / 255
            out = loaded.predict(x.requires_grad_())
            self.assertEqual(out.rgb.shape, x.shape)
            self.assertFalse(out.rgb.requires_grad)
            self.assertFalse(out.relevance.requires_grad)
            with self.assertRaisesRegex(ValueError, "uint8"):
                loaded.predict(self.rgb.astype("float32"))

    def test_legacy_formats(self):
        from egogap.student.evp import EVP, blend, dilated_black

        torch = self.torch
        net = EVP(grid=(3, 4)).eval()
        v = torch.ones(512)
        x = torch.from_numpy(self.rgb[:1]).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            image, mask = net(x, v[None])
        self.assertTrue(torch.equal(image, dilated_black(x, mask)))
        for text in [{"prompts": {"Pick": v}, "sigma": 4.0}, {"instruction": "Pick", "text": v}]:
            state = {"grid": net.grid, "weights": net.state_dict(), **text}
            torch.save(state, self.path)
            with Student(config={"student": {"checkpoint": self.path}}, device="cpu") as loaded:
                pred = loaded.predict(x)
                torch.testing.assert_close(pred.rgb, image)
                torch.testing.assert_close(pred.relevance, mask)
            config = {"student": {"preprocessing": "soft"}}
            with Student(config=config, checkpoint=self.path, device="cpu") as loaded:
                pred = loaded.predict(x)
                torch.testing.assert_close(pred.rgb, blend(x, mask))
                torch.testing.assert_close(pred.relevance, mask)

    def test_invalid_data_and_state(self):
        student = Student(config=self.config)
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            student.predict(self.rgb)
        result = self.label("one")
        with self.assertRaisesRegex(ValueError, "separate"):
            student.fit(result, validation=result.path)
        with self.assertRaisesRegex(ValueError, "finite"):
            result.relevance[0, 1, 1] = np.nan
            student.fit(result)
        result.valid_mask[:] = False
        with self.assertRaisesRegex(ValueError, "valid label"):
            student.fit(result)

    def test_selecting_another_backend_needs_no_evp_assets(self):
        torch = self.torch

        class Tiny(torch.nn.Module):
            def __init__(self, grid):
                super().__init__()
                self.features = torch.nn.AdaptiveAvgPool2d(grid)
                self.bias = torch.nn.Parameter(torch.zeros(1))

            def head(self, features, text):
                return (features.mean(1) + text[:, :, None] + self.bias).sigmoid()

            def forward(self, x, text):
                return x, self.head(self.features(x), text)

        backend = SimpleNamespace(
            build=lambda cfg, grid, pretrained: Tiny(grid),
            encode_prompts=lambda prompts, cfg: {
                p: torch.tensor([float(p == "A")]) for p in prompts
            },
        )
        self.config["student"]["model"] = "tiny"
        with patch.dict(MODELS, tiny=lambda: backend):
            a, b = self.label("a", "A"), self.label("b", "B")
            student = Student(config=self.config)
            a.valid_mask[0] = False
            metrics = student.fit([a, b], output=self.path)
            self.assertEqual(metrics["train_frames"], 3)
            self.assertEqual(metrics["selected_epoch"], 2)
            with Student(model="tiny", checkpoint=self.path, device="cpu") as restored:
                with self.assertRaisesRegex(ValueError, "instruction"):
                    restored.predict(self.rgb)
                y = restored.predict(self.rgb, "A").relevance
                self.assertTrue((y > restored.predict(self.rgb, "B").relevance).all())
            # A backend with a two-argument forward also supports projected labels.
            keep = np.zeros(self.rgb.shape[:-1], dtype=bool)
            keep[:, 0, 0] = True
            for mode in ("grid", "dilate"):
                cfg = {"end_effector": {"preprocessing": mode}}
                with Student(
                    model="tiny", config=cfg, checkpoint=self.path, device="cpu"
                ) as masked:
                    pred = masked.predict(self.rgb, "A", batch_size=2, end_effector_mask=keep)
                expected = y.copy()
                expected[:, 0, 0] = 1
                np.testing.assert_allclose(pred.relevance, expected, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "Checkpoint model"):
                Student(checkpoint=self.path, device="cpu")
