import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from egogap.config import load_config
from egogap.video import Video


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.video = Video(
            Path("demo"),
            1280,
            720,
            20,
            [i / 20 for i in range(420)],
            list(range(420)),
            "1/20",
            0,
            "",
        )
        self.cfg = load_config()

    def test_context_and_targets_are_independent(self):
        ids = self.video.context_indices(self.cfg.context)
        self.assertEqual(len(ids), 16)
        self.assertEqual((ids[0], ids[-1]), (0, 419))
        self.assertNotIn(48, ids)
        self.assertEqual(self.video.targets(self.cfg.annotation), list(range(420)))
        self.cfg.annotation.frames = [48, 144, 241, 246, 282]
        self.assertEqual(self.video.targets(self.cfg.annotation), self.cfg.annotation.frames)
        self.assertEqual(ids, self.video.context_indices(self.cfg.context))

    def test_window_and_manual_context(self):
        self.cfg.context.sampling = "manual"
        self.cfg.context.frame_indices = [1, 8, 241, 246]
        self.cfg.annotation.start_frame = 7
        self.cfg.annotation.stride = 3
        self.cfg.annotation.end_frame = 15
        self.assertEqual(self.video.targets(self.cfg.annotation), [7, 10, 13])
        self.assertEqual(self.video.context_indices(self.cfg.context), [1, 8, 241, 246])

    def test_invalid_and_short_inputs(self):
        for ids in ([], [1, 1], [5, 2], [420]):
            self.cfg.annotation.frames = ids
            with self.assertRaises(ValueError):
                self.video.targets(self.cfg.annotation)
        self.video.timestamps = [0.0, 0.1]
        self.assertEqual([0, 1], self.video.context_indices(self.cfg.context))

    def test_overrides_are_recursive_and_strict(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "custom.yaml"
            file.write_text("grid: {box: {width: 5}}\nannotation: {stride: 5}")
            cfg = load_config(file, {"annotation": {"stride": 2}})
            self.assertEqual(cfg.annotation.stride, 2)
            self.assertEqual(cfg.grid.box.width, 5)
            self.assertEqual(cfg.grid.box.color, (255, 32, 32))
            self.assertEqual(cfg.grid.cols, 16)
            for change in (
                {"grid": {"row": 7}},
                {"model": {"gpu": "1,1"}},
                {"annotation": {"stride": 0}},
            ):
                with self.assertRaises(ValueError):
                    load_config(file, change)
