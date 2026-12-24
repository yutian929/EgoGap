"""CPU coverage for the public Python API, including the persistent worker protocol."""

import logging
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import yaml
from PIL import Image
from test_pipeline import FakeTeacher

import egogap
from egogap import Result, Teacher, load_config, resume
from egogap.teacher.worker import run_worker
from egogap.video import Video
from egogap.visualization.video import mp4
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
                    "teacher": {
                        "model": str(self.root),
                        "gpu": "2",
                        "context": {"num_frames": 2},
                        "grid": {"cols": 4, "rows": 3, "box": {"color": "blue", "width": 2}},
                    },
                    "visualization": {"enabled": False},
                    "output": {"save_rgb": False},
                    "logging": {"progress_bar": False},
                }
            )
        )
        self.frames = np.zeros((5, 96, 128, 3), np.uint8)
        self.frames[:, :, :, 0] = np.arange(5)[:, None, None] * 45
        self.enterContext(patch("egogap.teacher.parallel.gpu_memory", return_value={}))

    def test_partial_config_and_api_overrides(self):
        with (
            patch.dict(os.environ, EGOGAP_TEACHER_MODEL="/unused"),
            Teacher(config=self.config, gpu=0, grid=(8, 6)) as teacher,
        ):
            cfg = teacher.config
            self.assertEqual(cfg.model_path, self.root)
            self.assertEqual(cfg.gpu, "0")
            self.assertEqual((cfg.grid.cols, cfg.grid.rows), (8, 6))
            self.assertEqual(cfg.grid.box.color_description, "blue")
            cfg.gpu = "9"
            self.assertEqual(teacher.config.gpu, "0")
        self.assertIsNone(load_config().teacher.grid.box.width)
        with self.assertRaises(ValueError):
            load_config({"teacher": {"grid": {"columns": 3}}})
        with self.assertRaises(ValueError):
            Teacher(config={"teacher": {"grid": {"rows": 0}}})

    def test_config_round_trip_and_independent_instances(self):
        self.assertEqual(egogap.load_config().teacher.grid.cols, 16)
        cfg = egogap.load_config(self.config)
        self.assertIsInstance(cfg, egogap.Config)
        cfg.teacher.grid.box.width = 3
        path = cfg.save(self.root / "resolved.yaml")
        self.assertEqual(egogap.load_config(path), cfg)
        with self.assertRaises(FileExistsError):
            cfg.save(path)
        with egogap.Teacher(config=cfg, gpu=0) as teacher:
            cfg.teacher.grid.box.width = 4
            self.assertEqual(teacher.config.grid.box.width, 3)
            self.assertEqual(teacher.config.gpu, "0")
            self.assertEqual(cfg.teacher.gpu, "2")
            self.assertEqual(teacher.config.scoring.min_probability_mass, 0.95)

    @patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_arrays_sparse_save_visualize_and_resume(self, submit):
        original_handlers = list(logging.getLogger().handlers)
        with Teacher(config=self.config, gpu="0,1") as teacher:
            result = teacher.annotate(self.frames, "Pick up.", fps=25, target_frames=[1, 3])
            self.assertEqual(teacher.config.annotation.stride, 1)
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

    @patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_auto_width_is_per_run_and_visualization_is_opt_in(self, submit):
        with Teacher(model=self.root, grid=(4, 3)) as teacher:
            for w, expected in [(80, 2), (128, 3)]:
                frames = np.zeros((1, 3 * w // 4, w, 3), dtype=np.uint8)
                run = self.root / str(w)
                teacher.annotate(frames, "Pick up.", fps=20, output=run)
                self.assertEqual(read_json(run / "grid_config.json")["box"]["width"], expected)
                self.assertEqual(egogap.Config.from_run(run).teacher.grid.box.width, expected)
                self.assertFalse((run / "visualization").exists())
                self.assertFalse((run / "frames/000000/rgb.jpg").exists())
            self.assertIsNone(teacher.config.grid.box.width)
        cfg = {"visualization": {"enabled": True}}
        with Teacher(config=cfg, model=self.root, grid=(4, 3)) as teacher:
            run = self.root / "rendered"
            teacher.annotate(self.frames[:1], "Pick up.", fps=20, output=run)
            self.assertTrue((run / "visualization/report.html").is_file())
            self.assertTrue((run / "visualization/overlay.mp4").is_file())

    @patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_video_path_and_output_collision(self, submit):
        video = self.root / "demo.mp4"
        with mp4(video, (128, 96), 20) as encode:
            for frame in self.frames:
                encode(Image.fromarray(frame))
        run = self.root / "video"
        with egogap.Teacher(config=self.config, grid=(8, 6)) as teacher:
            result = teacher.annotate(video, "Pick up.", target_frames=[0, 4], output=run)
        np.testing.assert_array_equal(result.frame_indices, [0, 4])
        np.testing.assert_allclose(result.timestamps, [0.0, 0.2])
        self.assertEqual(Result(run).relevance.shape, (2, 6, 8))
        self.assertFalse((run / "input.npy").exists())
        with Teacher(config=self.config) as teacher, self.assertRaises(FileExistsError):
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

    def three_signal(self):
        return load_config(
            self.config, {"teacher": {"context": {"sampling": "three_signal", "num_frames": 3}}}
        )

    def test_missing_and_misaligned_trajectories_fail_before_snapshot(self):
        pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (5, 1))
        output = self.root / "invalid"
        with (
            Teacher(config=self.three_signal()) as teacher,
            patch("egogap.teacher.parallel.WorkerPool.submit") as submit,
        ):
            for trajectory, error in [
                (None, "requires trajectory"),
                ({}, "map arm names"),
                ({"a": (pose[:4], np.ones(4))}, "4 samples for 5 video frames"),
                ({"a": (pose, np.ones(4))}, "one scalar or vector"),
                ({"a": (pose, [0, 0, 0, np.nan, 0])}, "non-finite"),
                ({"a": (pose, np.full(5, 15.0))}, "calibrated ranges"),
                ({"a": (pose * 0, np.zeros(5))}, "Zero quaternion"),
            ]:
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    teacher.annotate(
                        self.frames, "Test", fps=30, trajectory=trajectory, output=output
                    )
                self.assertFalse(output.exists())
            submit.assert_not_called()

    @patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_three_signal_episode_isolation_and_resume(self, submit):
        cfg = self.three_signal()
        pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (5, 1))
        run = self.root / "one"
        with Teacher(config=cfg) as teacher:
            for at in (1, 3):
                hand = (np.arange(5) >= at).astype(float)
                traj = {"arm": (pose, np.column_stack((hand, 1 - hand)))}
                dest = run if at == 1 else self.root / "two"
                result = teacher.annotate(
                    self.frames, "Reach", fps=30, trajectory=traj, target_frames=[2], output=dest
                )
                expected = [0, at, 4]
                self.assertEqual(result.context_indices, expected)
                self.assertEqual(result.frame_indices.tolist(), [2])
                self.assertEqual(
                    result.context_indices,
                    egogap.sample_context(cfg.teacher.context, 5, fps=30, trajectory=traj),
                )
                np.testing.assert_array_equal(
                    np.load(dest / "context/video.npy"), self.frames[expected]
                )
                saved = egogap.Config.from_run(dest)
                self.assertEqual(saved.teacher.context, cfg.teacher.context)
                self.assertNotIn("trajectory", saved.model_dump())
                self.assertFalse(read_json(dest / "context/sampling.json")["do_sample_frames"])
            with self.assertRaisesRegex(ValueError, "requires trajectory"):
                teacher.annotate(self.frames, "Missing", fps=30)
        (run / "frames/000002/relevance.npy").write_bytes(b"broken")
        with patch("egogap.sampling.select_frames", side_effect=AssertionError("resampled")):
            self.assertEqual(resume(run).context_indices, [0, 1, 4])
        self.assertEqual(submit.call_count, 3)
        write_json(run / "context/sampling.json", {"frames_indices": [0, 3, 4]})
        with self.assertRaisesRegex(ValueError, "changed"):
            resume(run)

    @patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_three_signal_mp4_and_pil(self, submit):
        pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (5, 1))
        trajectory = {"arm": (pose, np.array([1.0, 0.0, 0.0, 0.0, 0.0]))}
        images = list(map(Image.fromarray, self.frames))
        path = self.root / "video.mp4"
        with mp4(path, (128, 96), 20) as encode:
            for im in images:
                encode(im)
        with Teacher(config=self.three_signal()) as teacher:
            with patch.object(Video, "inspect", wraps=Video.inspect) as inspect:
                video = teacher.annotate(
                    path, "Move", trajectory=trajectory, target_frames=[3], output=self.root / "mp4"
                )
                inspect.assert_called_once()
            pil = teacher.annotate(
                images,
                "Move",
                fps=20,
                trajectory=trajectory,
                target_frames=[3],
                output=self.root / "pil",
            )
        self.assertEqual(video.context_indices, [0, 1, 4])
        self.assertEqual(pil.context_indices, video.context_indices)
        self.assertEqual(submit.call_count, 2)

    @patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_per_call_frame_lists_override_sampling_and_stride(self, submit):
        cfg = self.three_signal()
        cfg.teacher.annotation.stride = 2
        with Teacher(config=cfg) as teacher:
            result = teacher.annotate(
                self.frames,
                "Pick up.",
                fps=25,
                context_frames=np.array([1, 3]),
                target_frames=range(0, 5, 3),
                output=self.root / "selected",
            )
            self.assertEqual(result.context_indices, [1, 3])
            self.assertEqual(result.frame_indices.tolist(), [0, 3])
            saved = egogap.Config.from_run(result.path).teacher
            self.assertEqual(saved.inference.batch_size, 12)
            self.assertEqual(saved.grid.box.width, 2)
            self.assertIsNone(teacher.config.inference.batch_size)
            self.assertEqual(resume(result.path).context_indices, [1, 3])
            with self.assertRaisesRegex(ValueError, "requires trajectory"):
                teacher.annotate(self.frames, "Next", fps=25)
            result = teacher.annotate(self.frames, "Next", fps=25, context_frames=[0, 4])
            self.assertEqual(result.frame_indices.tolist(), [0, 2, 4])
            self.assertEqual(result.context_indices, [0, 4])
            with self.assertRaisesRegex(ValueError, "context_frames"):
                teacher.annotate(self.frames, "Next", fps=25, context_frames=[0, 0])

    def test_context_mode_configuration(self):
        self.assertEqual(load_config().teacher.context.sampling, "uniform")
        cfg = self.three_signal()
        self.assertEqual(load_config(cfg.save(self.root / "motion.yaml")), cfg)
        for patch_cfg in [{"num_frames": 1}, {"frame_indices": [0, 2]}, {"sampling": "unknown"}]:
            with self.assertRaises(ValueError):
                load_config(cfg, {"teacher": {"context": patch_cfg}})
        uniform = load_config(cfg, {"teacher": {"context": {"sampling": "uniform"}}})
        self.assertEqual(
            egogap.sample_context(uniform.teacher.context, 5, fps=30, trajectory={}), [0, 2, 4]
        )

    @unittest.skipUnless(find_spec("h5py"), "optional RoboTwin dependency")
    @patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit)
    def test_robotwin_switch_sampling_in_yaml(self, submit):
        import h5py

        from experiments.robotwin.data import episode_inputs, prepare_context

        episode = self.root / "data/episode0.hdf5"
        episode.parent.mkdir()
        (self.root / "instructions").mkdir()
        write_json(self.root / "instructions/episode0.json", {"seen": ["Lift"]})
        with h5py.File(episode, "w") as f:
            f["observation/head_camera/rgb"] = self.frames
        self.enterContext(patch("experiments.robotwin.data.episode_fps", return_value=30))

        def read(context):
            return episode_inputs(context, root=self.root, index=0, fps=30)

        for method in ("uniform", "three_signal"):
            cfg = load_config(
                self.config, {"teacher": {"context": {"sampling": method, "num_frames": 3}}}
            )
            path = cfg.save(self.root / f"{method}.yaml")
            if method == "three_signal":
                with self.assertRaisesRegex(ValueError, "requires RoboTwin endpose"):
                    read(cfg.teacher.context)
                pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (5, 1))
                with h5py.File(episode, "a") as f:
                    for arm in ("left", "right"):
                        f[f"endpose/{arm}_endpose"] = pose
                        f[f"endpose/{arm}_gripper"] = [0, 1, 1, 1, 1]
            _, ids = prepare_context(self.root, 0, cfg.teacher.context)
            self.assertEqual(ids, [0, 2, 4] if method == "uniform" else [0, 1, 4])
            with Teacher(config=path) as teacher:
                inputs = read(teacher.config.context)
                self.assertEqual("trajectory" in inputs, method == "three_signal")
                result = teacher.annotate(**inputs, target_frames=[3], output=self.root / method)
                self.assertEqual(result.context_indices, ids)
        self.assertEqual(submit.call_count, 2)

    def test_process_reuses_model_with_fresh_context(self):
        # Keep real sockets, run locks, progress publication and shutdown. Only stub the model.
        popen = subprocess.Popen
        bootstrap = """
import socket, sys
from functools import partial
from egogap.teacher import worker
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
            patch("egogap.teacher.session.environment", return_value={}),
            patch("egogap.teacher.parallel.find_spec", return_value=True),
            patch("egogap.teacher.parallel.subprocess.Popen", side_effect=launch) as start,
            Teacher(config=self.config) as teacher,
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
