"""End-effector labels on sparse Teacher runs and online Student batches."""

import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
from test_student import TeacherFixtures

from egogap import (
    Result,
    Student,
    Teacher,
    apply_end_effector,
    end_effector_cells,
    load_config,
    resume,
)
from egogap.end_effector import render_teacher
from egogap.student.data import Episode
from egogap.teacher.session import signature
from egogap.writer import read_json
from experiments.robotwin.end_effector import end_effector_ids, load_mask, visible_mask


class EndEffectorTests(TeacherFixtures):
    def setUp(self):
        super().setUp()
        self.cfg = load_config({"end_effector": {"enabled": True, "margin_px": 1}})
        self.cfg.teacher.model = str(self.root)
        self.cfg.teacher.grid.rows = 3
        self.cfg.teacher.grid.cols = 4
        self.mask = np.zeros(self.rgb.shape[:-1], bool)
        self.mask[1, 0, 0] = True
        self.mask[4, 48, 95] = True  # margin crosses a cell boundary
        self.cells = np.zeros((5, 3, 4), bool)
        self.cells[1, 0, 0] = True
        self.cells[4, 1, 2:] = True
        self.expanded = np.zeros_like(self.mask)
        self.expanded[1, :64, :64] = True
        self.expanded[4, :, 32:] = True

    def test_switch_margin_and_validation(self):
        self.assertFalse(load_config().end_effector.enabled)
        self.assertEqual(self.cfg, load_config(self.cfg.save(self.root / "on.yaml")))
        for bad in ({"enabled": "false"}, {"margin_px": -1}, {"margin_px": 1.5}, {"margin": 2}):
            with self.assertRaises(ValueError):
                load_config({"end_effector": bad})
        blank = np.zeros(self.cells.shape, np.float32)
        self.assertIs(apply_end_effector(blank, None, load_config().end_effector), blank)
        y = apply_end_effector(blank, self.mask, self.cfg.end_effector)
        np.testing.assert_array_equal(y, self.cells)
        self.assertFalse(blank.any())
        for bad in (None, self.mask[0], self.mask[:-1], self.mask.astype("uint8")):
            with self.assertRaisesRegex(ValueError, "end_effector_mask"):
                apply_end_effector(blank, bad, self.cfg.end_effector)

    def test_preprocessing_yaml_and_overrides(self):
        for mode in ("none", "grid", "dilate"):
            path = self.root / f"{mode}.yaml"
            path.write_text(f"end_effector:\n  preprocessing: {mode}\n")
            cfg = load_config(path)
            self.assertEqual(cfg.end_effector.preprocessing, mode)
            self.assertEqual(cfg.end_effector.enabled, mode != "none")
            self.assertEqual(load_config(cfg.save(self.root / f"{mode}-saved.yaml")), cfg)
        self.assertFalse(
            load_config(cfg, {"end_effector": {"preprocessing": None}}).end_effector.enabled
        )
        self.assertEqual(self.cfg.end_effector.preprocessing, "inherit")
        overridden = load_config(
            {"end_effector": {"enabled": False}}, {"end_effector": {"preprocessing": "grid"}}
        )
        self.assertEqual(overridden.end_effector.preprocessing, "grid")
        with self.assertRaises(ValueError):
            load_config({"end_effector": {"preprocessing": "bad"}})

    def test_single_pixel_marks_one_grid_cell_before_dilation(self):
        mask = np.zeros((240, 320), bool)
        mask[100, 159] = True
        cells = end_effector_cells(mask, (12, 16))
        np.testing.assert_array_equal(np.argwhere(cells), [[5, 7]])
        expected = np.zeros_like(mask)
        expected[80:140, 120:180] = True
        rgb = np.ones((*mask.shape, 3), np.uint8)
        np.testing.assert_array_equal(render_teacher(rgb, cells)[:, :, 0], expected)
        for mode, count in (("none", 0), ("grid", 400), ("dilate", 3600)):
            rendered = render_teacher(
                rgb, np.zeros_like(cells), end_effector_cells=cells, end_effector_preprocessing=mode
            )
            self.assertEqual(rendered[:, :, 0].sum(), count)
        self.assertEqual(end_effector_cells(mask, (12, 16), margin_px=1).sum(), 4)
        self.assertEqual(cells.sum(), 1)

    @unittest.skipUnless(find_spec("torch"), "install egogap[student]")
    def test_nondivisible_resolution_matches_nearest(self):
        import torch
        import torch.nn.functional as F

        grids = torch.arange(12).float().reshape(1, 1, 3, 4)
        ids = F.interpolate(grids, (7, 9), mode="nearest").long().flatten()
        pixels = np.eye(63, dtype=bool).reshape(-1, 7, 9)
        expected = F.one_hot(ids, 12).bool().reshape(-1, 3, 4)
        np.testing.assert_array_equal(end_effector_cells(pixels, (3, 4)), expected)
        scores = torch.zeros((63, 3, 4))
        self.cfg.end_effector.margin_px = 0
        merged = apply_end_effector(scores, pixels, self.cfg.end_effector)
        torch.testing.assert_close(merged, expected.float())
        self.assertFalse(scores.any())

    def test_teacher_render_sparse_saved_resume_and_existing_run(self):
        ids = [1, 4]
        self.cfg.teacher.gpu = "0,1"
        self.cfg.visualization.enabled = True
        self.cfg.visualization.save_query_examples = True
        self.cfg.visualization.export_video = False
        with Teacher(config=self.cfg) as teacher:
            with self.assertRaisesRegex(ValueError, "end_effector_mask"):
                teacher.annotate(self.rgb, "Pick", fps=25)
            result = teacher.annotate(
                self.rgb, "Pick", fps=25, target_frames=ids, end_effector_mask=self.mask
            )
            run = result.save(self.root / "saved")
        np.testing.assert_array_equal(np.load(run / "end_effector_mask.npy"), self.mask[ids])
        # Repair one shard without shifting its mask to the first selected frame.
        (run / "frames/000004/relevance.npy").write_bytes(b"changed")
        restored = resume(run)
        np.testing.assert_array_equal(result.relevance, restored.relevance)
        plain = self.label("plain")
        expected = np.where(self.cells[ids], 1.0, plain.relevance)
        for loaded in (restored, Result(run)):
            np.testing.assert_array_equal(loaded.end_effector_cells, self.cells[ids])
            np.testing.assert_array_equal(loaded.raw_relevance, plain.relevance)
            np.testing.assert_array_equal(loaded.probabilities, plain.probabilities)
            np.testing.assert_array_equal(loaded.relevance, expected)
            np.testing.assert_array_equal(loaded.valid_mask, plain.valid_mask | self.cells[ids])
            self.assertTrue(loaded.valid_mask[0, 0, 0])
            self.assertFalse(loaded.valid_mask[1, 0, 0])
            np.testing.assert_array_equal(loaded.render_rgb(), self.rgb[ids])
            np.testing.assert_array_equal(loaded.render_rgb(config={}), plain.render_rgb())
        rgb, targets, valid = next(Episode.load(run).batches(2))
        np.testing.assert_array_equal(rgb, self.rgb[ids])
        np.testing.assert_array_equal(targets, expected)
        np.testing.assert_array_equal(valid, np.isfinite(expected))
        row = json.loads((run / "frames/000001/cells.jsonl").read_text().splitlines()[0])
        self.assertTrue(row["end_effector"] and row["valid"])
        self.assertEqual(row["score"], 1.0)
        self.assertFalse(row["raw_valid"])
        self.assertIsNone(row["raw_score"])
        plain.relevance.fill(np.nan)
        with self.assertRaisesRegex(ValueError, "end_effector_mask"):
            plain.render_rgb(config=self.cfg)
        np.testing.assert_array_equal(
            plain.render_rgb(config=self.cfg, end_effector_mask=self.mask),
            self.rgb[ids] * self.expanded[ids, ..., None],
        )
        self.assertTrue(np.isnan(plain.relevance).all())
        (run / "end_effector_mask.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            resume(run)
        with self.assertRaisesRegex(ValueError, "changed"):
            restored.render_rgb()

    def test_grid_saved_labels_and_rerendering(self):
        ids = [1, 4]
        self.cfg.end_effector.preprocessing = "grid"
        self.cfg.output.save_probabilities = False
        with Teacher(config=self.cfg) as teacher:
            result = teacher.annotate(
                self.rgb, "Pick", fps=25, target_frames=ids, end_effector_mask=self.mask
            )
            result.save(self.root / "grid")
        result = resume(result.path)
        np.testing.assert_array_equal(result.end_effector_cells, self.cells[ids])
        np.testing.assert_array_equal(result.relevance[self.cells[ids]], 1.0)
        self.assertIsNone(result.probabilities)
        # Isolate the projection from the fake teacher's uniformly high scores.
        result.raw_relevance.fill(0)
        kept = self.cells[ids].repeat(32, 1).repeat(32, 2)
        np.testing.assert_array_equal(result.render_rgb(), self.rgb[ids] * kept[..., None])
        self.cfg.end_effector.preprocessing = "dilate"
        np.testing.assert_array_equal(
            result.render_rgb(config=self.cfg), self.rgb[ids] * self.expanded[ids, ..., None]
        )
        self.cfg.end_effector.preprocessing = "none"
        self.assertFalse(result.render_rgb(config=self.cfg).any())
        with Teacher(config=self.cfg) as teacher:
            plain = teacher.annotate(self.rgb, "Pick", fps=25, target_frames=ids)
            self.assertIsNone(plain.end_effector_cells)
            self.assertFalse((plain.path / "end_effector_mask.npy").exists())

    def test_pre_switch_signature_and_actor_mapping(self):
        import yaml

        from egogap import Config

        run = self.label("legacy").path
        path = run / "config.yaml"
        params = yaml.safe_load(path.read_text())
        params.pop("end_effector")
        path.write_text(yaml.safe_dump(params))
        meta = read_json(run / "metadata.json")
        self.assertEqual(
            signature(Config.from_run(run), meta, read_json(run / "messages.json")),
            meta["fingerprint"],
        )
        links = [
            SimpleNamespace(name=name, entity=SimpleNamespace(per_scene_id=i))
            for i, name in enumerate(
                [
                    "fl_link6",
                    "left_camera",
                    "fl_link7",
                    "fl_link8",
                    "fr_link6",
                    "right_camera",
                    "fr_link7",
                    "fr_link8",
                ],
                11,
            )
        ]
        robot = SimpleNamespace(left_entity=SimpleNamespace(get_links=lambda: links))
        actors = np.arange(10, 20).reshape(2, 5)
        np.testing.assert_array_equal(
            visible_mask(actors, end_effector_ids(robot)), np.isin(actors, [11, 13, 14, 15, 17, 18])
        )
        np.testing.assert_array_equal(visible_mask(actors, [11, 13]), np.isin(actors, [11, 13]))
        path = self.root / "masks.npz"
        both = np.stack([self.mask, self.mask[::-1]], axis=1)
        np.savez(path, envelope=both, t=np.arange(len(both)))
        np.testing.assert_array_equal(load_mask(path), both.any(axis=1))
        np.savez(path, envelope=both, t=np.arange(len(both))[::-1])
        with self.assertRaises(ValueError):
            load_mask(path)

    @unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "install egogap[student]")
    def test_independent_task_and_end_effector_preprocessing(self):
        import torch

        from egogap.student.evp import blend, preprocess

        raw = torch.zeros(1, 12, 16)
        raw[0, 2, 3] = 0.5
        cells = torch.zeros_like(raw, dtype=torch.bool)
        cells[0, 7, 10] = True
        rgb = torch.rand(1, 3, 240, 320)
        for task in ("dilate", "grid", "none", "soft"):
            if task == "soft":
                baseline = blend(rgb, raw)
            elif task == "none":
                baseline = rgb
            else:
                baseline = torch.zeros_like(rgb)
                s = 20 if task == "dilate" else 0
                region = (..., slice(40 - s, 60 + s), slice(60 - s, 80 + s))
                baseline[region] = rgb[region]
            for mode in ("grid", "dilate", "none"):
                with self.subTest(task=task, mode=mode):
                    image, labels = preprocess(
                        rgb,
                        raw,
                        preprocessing=task,
                        end_effector_cells=cells,
                        end_effector_preprocessing=mode,
                    )
                    expected = baseline.clone()
                    if mode != "none":
                        s = 20 if mode == "dilate" else 0
                        region = (..., slice(140 - s, 160 + s), slice(200 - s, 220 + s))
                        expected[region] = rgb[region]
                    torch.testing.assert_close(image, expected)
                    torch.testing.assert_close(
                        labels, raw if mode == "none" else raw.masked_fill(cells, 1.0)
                    )
                    self.assertEqual(raw.sum(), 0.5)

    @unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "install egogap[student]")
    def test_student_both_modes_batched_and_single(self):
        import torch
        from PIL import Image

        from egogap.student.evp import EVP, blend

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        net = EVP(grid=(3, 4))
        with torch.no_grad():
            net.head.readout[-1].weight.zero_()
            net.head.readout[-1].bias.fill_(-10)
        path = self.root / "student.pt"
        torch.save(
            {"grid": net.grid, "weights": net.state_dict(), "prompts": {"A": torch.ones(512)}}, path
        )
        x = torch.from_numpy(self.rgb).movedim(-1, 1).float() / 255
        self.cfg.teacher.grid.rows = 12  # Student follows its checkpoint.
        for mode in ("soft", "dilate"):
            self.cfg.student.preprocessing = mode
            off = load_config(self.cfg, {"end_effector": {"enabled": False}})
            with Student(config=off, checkpoint=path, device="cpu") as base:
                before = base.predict(self.rgb, batch_size=2, end_effector_mask=self.mask)
            with Student(config=self.cfg, checkpoint=path, device="cpu") as student:
                for bad in (None, self.mask[:1], self.mask[0], self.mask.astype(float)):
                    with self.assertRaisesRegex(ValueError, "end_effector_mask"):
                        student.predict(self.rgb, end_effector_mask=bad)
                after = student.predict(self.rgb, batch_size=2, end_effector_mask=self.mask)
                labels = np.where(self.cells, 1.0, before.relevance)
                if mode == "soft":
                    soft = blend(x, torch.from_numpy(labels))
                    expected = soft.movedim(1, -1).mul(255).round().byte().numpy()
                else:
                    expected = self.rgb * self.expanded[..., None]
                np.testing.assert_array_equal(after.rgb, expected)
                np.testing.assert_array_equal(after.relevance, labels)
                one = student.predict(Image.fromarray(self.rgb[4]), end_effector_mask=self.mask[4])
                np.testing.assert_array_equal(one.rgb, expected[4])
                np.testing.assert_array_equal(one.relevance, labels[4])
                out = student.predict(
                    x, end_effector_mask=torch.from_numpy(self.mask), batch_size=3
                )
                np.testing.assert_array_equal(out.relevance, labels)
                np.testing.assert_array_equal(
                    out.rgb.movedim(1, -1).mul(255).round().byte(), expected
                )
        grid = self.cells.repeat(32, 1).repeat(32, 2)
        for mode, keep in (
            ("grid", grid),
            ("dilate", self.expanded),
            ("none", np.zeros_like(grid)),
        ):
            self.cfg.end_effector.preprocessing = mode
            with Student(config=self.cfg, checkpoint=path, device="cpu") as student:
                pred = student.predict(
                    self.rgb, batch_size=2, end_effector_mask=self.mask if mode != "none" else None
                )
            np.testing.assert_array_equal(pred.rgb, self.rgb * keep[..., None])
            np.testing.assert_array_equal(
                pred.relevance, before.relevance if mode == "none" else labels
            )
