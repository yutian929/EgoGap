"""Exercise the multimodal Student without downloading any model or importing Transformers."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_student import TeacherFixtures

from egogap import Student


@unittest.skipUnless(find_spec("torch"), "install egogap[student]")
class TestQwenStudent(TeacherFixtures):
    def setUp(self):
        super().setUp()
        import torch
        from torch import nn

        from egogap.student.qwen_vl import WIDTH, load_base

        self.torch = torch
        self.real_loader = load_base
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.cfg = {
            "student": {
                "model": "qwen-vl-0.8b",
                "device": "cpu",
                "qwen_vl": {"model_dir": self.root},
                "train": {"epochs": 2, "batch_size": 2, "flip": True},
            }
        }
        self.path = self.root / "head.pt"
        self.tasks = []

        class Inputs(dict):
            def to(self, device):
                return self

        def processor(*, images, text, do_resize, do_rescale, return_tensors):
            self.assertEqual(images.shape[1:], (3, 96, 128))
            self.assertFalse(do_resize or do_rescale)
            self.assertEqual(len(text), len(images))
            self.assertTrue(text[0].startswith("Task: "))
            self.assertTrue(text[0].endswith("<|vision_start|><|image_pad|><|vision_end|>"))
            task = text[0].splitlines()[0][6:]
            self.tasks.append(task)
            return Inputs(
                image_grid_thw=torch.tensor([[1, 6, 8]] * len(images)),
                input_ids=torch.tensor([[int(task == "B"), *([2] * 12), 0]] * len(images)),
            )

        class Frozen(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(image_token_id=2)
                self.weight = nn.Parameter(torch.linspace(-1, 1, WIDTH))

            def train(self, mode=True):
                if mode:
                    raise AssertionError("Frozen multimodal backbone entered training mode")
                return super().train(False)

            def forward(self, *, input_ids, image_grid_thw, use_cache, return_dict):
                assert not self.training and not self.weight.requires_grad and not use_cache
                tokens = self.weight.expand(len(input_ids), 12, -1)
                hidden = (1 - 2 * input_ids[:, :1, None]) * self.weight.expand(*input_ids.shape, -1)
                return SimpleNamespace(
                    image_outputs=SimpleNamespace(pooler_output=tokens.unbind()),
                    last_hidden_state=hidden,
                )

        self.load = self.enterContext(
            patch(
                "egogap.student.qwen_vl.load_base",
                side_effect=lambda path, device: (Frozen(), processor),
            )
        )

    def test_fit_reload_conditioning_projection_and_refit(self):
        a, b = self.label("one", "A"), self.label("two", "B")
        dev = self.label("dev", "B")
        with Student(config=self.cfg) as student:
            self.load.assert_not_called()
            metrics = student.fit([a, b], validation=dev, output=self.path)
            self.assertEqual(self.tasks, ["A", "A", "B", "B", "B"])
            self.assertEqual(self.load.call_args.args[0], self.root.resolve())
            self.assertEqual(metrics["trainable"], 149825)
            self.assertEqual(metrics["train_frames"], 4)
            self.assertEqual(metrics["validation_frames"], 2)
            before = student.predict(self.rgb, "A", batch_size=2)
            other = student.predict(self.rgb, "B", batch_size=2)
            self.assertFalse(np.allclose(before.relevance, other.relevance))
        saved = self.torch.load(self.path, map_location="cpu", weights_only=True)
        self.assertEqual(saved["model"], "qwen-vl-0.8b")
        self.assertEqual(sum(v.numel() for v in saved["weights"].values()), 149825)
        with self.assertRaisesRegex(ValueError, "Checkpoint model"):
            Student(model="evp", device="cpu", checkpoint=self.path)
        with Student(config=self.cfg, checkpoint=self.path) as restored:
            with self.assertRaisesRegex(ValueError, "instruction"):
                restored.predict(self.rgb)
            after = restored.predict(self.rgb, "A", batch_size=2)
            np.testing.assert_array_equal(after.relevance, before.relevance)
            np.testing.assert_array_equal(after.rgb, before.rgb)
            self.assertEqual(restored.fit(a)["trainable"], 149825)
        cfg = {**self.cfg, "end_effector": {"preprocessing": "grid"}}
        with Student(config=cfg, checkpoint=self.path) as projected:
            mask = np.zeros(self.rgb.shape[:-1], bool)
            mask[:, 0, 0] = True
            p = projected.predict(self.rgb, "B", batch_size=2, end_effector_mask=mask)
            expected = other.relevance.copy()
            expected[:, 0, 0] = 1
            np.testing.assert_array_equal(p.relevance, expected)
            np.testing.assert_array_equal(p.rgb[:, 0, 0], self.rgb[:, 0, 0])

    def test_missing_base_and_invalid_grid(self):
        with self.assertRaisesRegex(FileNotFoundError, "student.qwen_vl.model_dir"):
            self.real_loader(self.root / "missing", self.torch.device("cpu"))
        result = self.label("one", "A")
        with Student(config=self.cfg) as student:
            student.fit(result)
            self.assertEqual(student.predict(self.rgb[0]).relevance.shape, (3, 4))
            with self.assertRaisesRegex(ValueError, "special tokens"):
                student.predict(self.rgb[0], "A <|image_pad|>")
            student._net.backbone.config.image_token_id = 3
            with self.assertRaisesRegex(ValueError, "Student grid"):
                student.predict(self.rgb[0], "A")
