"""CPU coverage for the public Python API, including the persistent worker protocol."""

import logging
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import yaml
from PIL import Image
from test_pipeline import FakeTeacher

import egogap
from egogap import EgoGap, Result, load_config, resume
from egogap.video import Video
from egogap.visualization.video import mp4
from egogap.worker import run_worker
from egogap.writer import read_json, write_json


def fake_submit(run, shard, gpu, folder, lock):
    run_worker(run, shard, FakeTeacher, status_dir=folder)
    return Mock(poll=Mock(return_value=None))


class TestAPI(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_json(self.root / "preprocessor_config.json", {"patch_size": 16, "merge_size": 2})
        write_json(
            self.root / "config.json",
            {"vision_config": {"patch_size": 16, "spatial_merge_size": 2}},
        )
        self.config = self.root / "small.yaml"
        self.config.write_text(
            yaml.safe_dump(
                {
                    "model": {"path": str(self.root), "gpu": "2"},
                    "context": {"num_frames": 2},
                    "grid": {"cols": 4, "rows": 3, "box": {"color": "blue", "width": 2}},
                    "visualization": {"enabled": False},
                    "output": {"save_rgb": False},
                    "logging": {"progress_bar": False},
                }
            )
        )
        self.frames = np.zeros((5, 96, 128, 3), np.uint8)
        self.frames[:, :, :, 0] = np.arange(5)[:, None, None] * 45
        self.enterContext(patch("egogap.parallel.gpu_memory", return_value={}))

    def test_partial_config_and_api_overrides(self):
        with (
            patch.dict(os.environ, EGOGAP_MODEL="/unused"),
            EgoGap(config=self.config, gpu=0, grid=(8, 6)) as teacher,
        ):
            cfg = teacher.config
            self.assertEqual(cfg.model.path, self.root)
            self.assertEqual(cfg.model.gpu, "0")
            self.assertEqual((cfg.grid.cols, cfg.grid.rows), (8, 6))
            self.assertEqual(cfg.grid.box.color_description, "blue")
            cfg.model.gpu = "9"
            self.assertEqual(teacher.config.model.gpu, "0")
        self.assertEqual(load_config({"grid": {"box": {"color": "cyan"}}}).grid.box.width, 4)
        with self.assertRaises(ValueError):
            load_config({"grid": {"columns": 3}})
        with self.assertRaises(ValueError):
            EgoGap(config={"grid": {"rows": 0}})

    def test_config_round_trip_and_independent_instances(self):
        self.assertEqual(egogap.load_config().grid.cols, 16)
        cfg = egogap.load_config(self.config)
        self.assertIsInstance(cfg, egogap.Config)
        cfg.grid.box.width = 3
        path = cfg.save(self.root / "resolved.yaml")
        self.assertEqual(egogap.load_config(path), cfg)
        with self.assertRaises(FileExistsError):
            cfg.save(path)
        with egogap.EgoGap(config=cfg, gpu=0) as teacher:
            cfg.grid.box.width = 4
            self.assertEqual(teacher.config.grid.box.width, 3)
            self.assertEqual(teacher.config.model.gpu, "0")
            self.assertEqual(cfg.model.gpu, "2")
            self.assertEqual(teacher.config.scoring.levels, ["No", "Yes"])

    @patch("egogap.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_arrays_sparse_save_visualize_and_resume(self, submit):
        original_handlers = list(logging.getLogger().handlers)
        with EgoGap(config=self.config, gpu="0,1") as teacher:
            result = teacher.annotate(self.frames, "Pick up.", fps=25, target_frames=[1, 3])
            self.assertEqual(teacher.config.annotation.frames, None)
            self.assertEqual(result.relevance.shape, (2, 3, 4))
            self.assertEqual(result.probabilities.shape, (2, 3, 4, 2))
            np.testing.assert_array_equal(np.isfinite(result.relevance), result.valid_mask)
            np.testing.assert_allclose(result.timestamps, [0.04, 0.12])
            np.testing.assert_array_equal(result.frame_indices, [1, 3])
            old = result.path
            saved = result.save(self.root / "saved")
            self.assertFalse(old.exists())
        self.assertEqual(logging.getLogger().handlers, original_handlers)
        self.assertEqual(submit.call_count, 2)
        np.testing.assert_array_equal(np.load(saved / "input.npy"), self.frames)
        meta = read_json(saved / "metadata.json")
        self.assertEqual(meta["sampling"]["frames_indices"], [0, 4])
        self.assertEqual(meta["video"]["path"], "input.npy")
        self.assertTrue(result.visualize(saved).is_file())
        self.assertTrue((saved / "visualization/comparison.mp4").exists())
        with self.assertRaises(FileExistsError):
            result.save(self.root)
        (saved / "frames/000001/relevance.npy").write_bytes(b"broken")
        repaired = resume(saved, gpu=0)
        self.assertEqual(submit.call_count, 3)
        np.testing.assert_array_equal(repaired.frame_indices, Result(saved).frame_indices)
        self.assertEqual(read_json(saved / "jobs.json")[0]["indices"], [1])
        (saved / "input.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            resume(saved)

    @patch("egogap.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_video_path_and_output_collision(self, submit):
        video = self.root / "demo.mp4"
        with mp4(video, (128, 96), 20) as encode:
            for frame in self.frames:
                encode(Image.fromarray(frame))
        run = self.root / "video"
        with egogap.EgoGap(config=self.config, grid=(8, 6)) as teacher:
            result = teacher.annotate(video, "Pick up.", target_frames=[0, 4], output=run)
        np.testing.assert_array_equal(result.frame_indices, [0, 4])
        np.testing.assert_allclose(result.timestamps, [0.0, 0.2])
        self.assertEqual(Result(run).relevance.shape, (2, 6, 8))
        self.assertFalse((run / "input.npy").exists())
        with EgoGap(config=self.config) as teacher, self.assertRaises(FileExistsError):
            teacher.annotate(video, "Pick up.", output=run)
        self.assertEqual(submit.call_count, 1)

    def test_pil_and_invalid_arrays(self):
        pil = [Image.fromarray(frame) for frame in self.frames]
        v = Video.snapshot(self.root, pil, 30)
        np.testing.assert_array_equal(np.load(v.path), self.frames)
        np.testing.assert_array_equal(np.asarray(next(v.frames([3]))[1]), self.frames[3])
        for frames, fps in (
            ([], 30),
            (pil, None),
            (self.frames, 0),
            (self.frames, float("nan")),
            (self.frames.astype(float), 30),
            (self.frames[..., :1], 30),
            ([pil[0], pil[0].resize((20, 10))], 30),
        ):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                Video.snapshot(self.root, frames, fps)

    def test_process_reuses_model_with_fresh_context(self):
        # Keep real sockets, run locks, progress publication and shutdown. Only stub the model.
        popen = subprocess.Popen
        bootstrap = """
import socket, sys
from functools import partial
from egogap import worker
sys.path.insert(0, sys.argv[2])
from test_pipeline import FakeTeacher
class Once(FakeTeacher):
    made = False
    def __init__(self, cfg):
        assert not Once.made
        Once.made = True
        super().__init__(cfg)
worker.run_worker = partial(worker.run_worker, teacher_cls=Once)
with socket.socket(fileno=int(sys.argv[1])) as sock:
    worker.serve(sock)
"""

        def launch(args, **kwargs):
            return popen(
                [sys.executable, "-u", "-c", bootstrap, args[-1], str(Path(__file__).parent)],
                **kwargs,
            )

        with (
            patch("egogap.session.environment", return_value={}),
            patch("egogap.parallel.find_spec", return_value=True),
            patch("egogap.parallel.subprocess.Popen", side_effect=launch) as start,
            EgoGap(config=self.config) as teacher,
        ):
            first = teacher.annotate(self.frames, "First", fps=30, output=self.root / "first")
            second = teacher.annotate(
                self.frames[::-1], "Second", fps=20, output=self.root / "second"
            )
            self.assertEqual(start.call_count, 1)
            self.assertIn("First", (first.path / "prompt.txt").read_text())
            self.assertIn("Second", (second.path / "prompt.txt").read_text())
            np.testing.assert_array_equal(np.load(second.path / "input.npy"), self.frames[::-1])
            np.testing.assert_allclose(second.timestamps, np.arange(5) / 20)
