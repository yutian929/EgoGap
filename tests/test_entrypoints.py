"""Exercise the installed CLI and checkout example without model downloads."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from test_api import fake_submit

from egogap import Result
from egogap.student import Prediction
from egogap.student.__main__ import main as student_cli
from egogap.writer import read_json, write_json
from examples import robotwin
from experiments.robotwin import data


class TestEntrypoints(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.rgb = np.zeros((4, 96, 128, 3), dtype=np.uint8)
        self.rgb[:, :, :, 0] = np.arange(4)[:, None, None] * 32
        self.masks = np.zeros(self.rgb.shape[:3], dtype=bool)
        self.masks[2, 0, 0] = True

    def test_student_model_override(self):
        config = self.root / "evp.yaml"
        config.write_text("student: {model: evp}\n")
        flags = ["--config", str(config), "--model", "qwen-vl-0.8b"]
        with patch("egogap.student.__main__.Student") as cls, redirect_stdout(io.StringIO()):
            model = cls.return_value.__enter__.return_value
            model.fit.return_value = {}
            student_cli([*flags, "train", "episode", "--output", str(self.root / "new.pt")])
            self.assertEqual(cls.call_args.kwargs["config"].student.model, "qwen-vl-0.8b")
            frames = self.root / "input.npy"
            np.save(frames, self.rgb)
            model.predict.return_value = Prediction(self.rgb[0], np.ones((3, 4)))
            student_cli([*flags, "predict", str(frames), "--output", str(self.root / "pred")])
            self.assertEqual(cls.call_args.kwargs["config"].student.model, "qwen-vl-0.8b")

    def test_student_cli_uses_explicit_mask_and_source_index(self):
        frames, masks = self.root / "frames.npy", self.root / "masks.npz"
        np.save(frames, self.rgb)
        np.savez(masks, envelope=self.masks[:, None], t=np.arange(4))
        config = self.root / "config.yaml"
        config.write_text("end_effector: {preprocessing: grid}\n")
        out = self.root / "out"
        with patch("egogap.student.__main__.Student") as cls:
            model = cls.return_value.__enter__.return_value
            model.predict.return_value = Prediction(self.rgb[2], np.ones((3, 4)))
            student_cli(
                [
                    "--config",
                    str(config),
                    "--device",
                    "cpu",
                    "predict",
                    str(frames),
                    "--frame",
                    "2",
                    "--end-effector-mask",
                    str(masks),
                    "--output",
                    str(out),
                ]
            )
        np.testing.assert_array_equal(model.predict.call_args.args[0], self.rgb[2])
        np.testing.assert_array_equal(
            model.predict.call_args.kwargs["end_effector_mask"], self.masks[2]
        )
        with Image.open(out / "rgb.png") as image:
            np.testing.assert_array_equal(image, self.rgb[2])
        self.assertEqual(np.load(out / "relevance.npy").shape, (3, 4))

    def test_student_cli_rejects_an_unused_mask(self):
        frames = self.root / "frames.npy"
        np.save(frames, self.rgb)
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            student_cli(
                [
                    "predict",
                    str(frames),
                    "--end-effector-mask",
                    "unused.npy",
                    "--output",
                    str(self.root / "out"),
                ]
            )
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("end_effector.preprocessing", err.getvalue())

    def test_robotwin_keeps_legacy_reader_imports(self):
        for name in (
            "CONFIG",
            "DATA",
            "ROOT",
            "decode_rgb",
            "episode_inputs",
            "episode_fps",
            "read_arms",
            "read_episode",
        ):
            self.assertIs(getattr(robotwin, name), getattr(data, name))

    @unittest.skipUnless(find_spec("h5py"), "optional RoboTwin dependency")
    def test_hdf5_preview_needs_no_video_or_teacher(self):
        import h5py

        file = self.root / "trajectory.hdf5"
        with h5py.File(file, "w") as f:
            for side in ("left", "right"):
                f[f"endpose/{side}_endpose"] = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (4, 1))
                f[f"endpose/{side}_gripper"] = [0, 0, 1, 1]
        with patch.object(robotwin, "Teacher") as teacher, redirect_stdout(io.StringIO()) as buf:
            robotwin.main(["--hdf5", str(file), "--fps", "30", "-n", "2"])
        teacher.assert_not_called()
        self.assertEqual(json.loads(buf.getvalue()), {"context_frames": [0, 3]})

    @unittest.skipUnless(find_spec("h5py"), "optional RoboTwin dependency")
    def test_demo_aligns_sparse_targets_through_fit_and_predict(self):
        import h5py

        for name in ("data", "instructions"):
            (self.root / name).mkdir()
        with h5py.File(self.root / "data/episode0.hdf5", "w") as file:
            file["observation/head_camera/rgb"] = self.rgb
        write_json(self.root / "instructions/episode0.json", {"seen": ["Lift"]})
        write_json(self.root / "preprocessor_config.json", {"patch_size": 16, "merge_size": 2})
        write_json(
            self.root / "config.json",
            {"vision_config": {"patch_size": 16, "spatial_merge_size": 2}},
        )
        cfg = self.root / "demo.yaml"
        cfg.write_text(f"teacher:\n  model: {self.root}\n  grid: {{rows: 3, cols: 4}}\n")
        masks = self.root / "masks.npy"
        np.save(masks, self.masks)
        out = self.root / "run"
        with (
            patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=fake_submit),
            patch("egogap.teacher.parallel.gpu_memory", return_value={}),
            patch.object(robotwin, "Student") as cls,
        ):
            model = cls.return_value.__enter__.return_value
            model.predict.return_value = Prediction(self.rgb[2], np.ones((3, 4)))
            robotwin.main(
                [
                    "--root",
                    str(self.root),
                    "--config",
                    str(cfg),
                    "--index",
                    "0",
                    "--fps",
                    "30",
                    "--sampling",
                    "uniform",
                    "-n",
                    "2",
                    "--targets",
                    "2",
                    "3",
                    "--end-effector",
                    "grid",
                    "--end-effector-mask",
                    str(masks),
                    "--output",
                    str(out),
                    "--fit",
                    "--student-model",
                    "qwen-vl-0.8b",
                ]
            )
        self.assertEqual(cls.call_args.kwargs["config"].student.model, "qwen-vl-0.8b")
        labels = Result(out)
        self.assertEqual(labels.context_indices, read_json(out / "selection.json")["frames"])
        self.assertEqual(labels.frame_indices.tolist(), [2, 3])
        self.assertTrue(labels.end_effector_cells[0, 0, 0])
        self.assertEqual(model.fit.call_args.args[0].path, out)
        self.assertEqual(model.fit.call_args.kwargs["output"], out / "student.pt")
        np.testing.assert_array_equal(model.predict.call_args.args[0], self.rgb[2])
        np.testing.assert_array_equal(
            model.predict.call_args.kwargs["end_effector_mask"], self.masks[2]
        )
        self.assertTrue((out / "processed_rgb.npy").is_file())
        self.assertTrue((out / "student_rgb.png").is_file())
