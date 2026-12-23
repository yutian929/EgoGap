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
        ids = self.video.context_indices(self.cfg.teacher.context)
        self.assertEqual(len(ids), 16)
        self.assertEqual((ids[0], ids[-1]), (0, 419))
        self.assertNotIn(1, ids)
        self.assertEqual(self.video.targets(self.cfg.teacher.annotation), list(range(420)))
        self.assertEqual(self.video.targets(self.cfg.teacher.annotation, [1, 2, 3]), [1, 2, 3])
        self.assertEqual(ids, self.video.context_indices(self.cfg.teacher.context))

    def test_explicit_window_overrides_stride(self):
        self.cfg.teacher.annotation.stride = 5
        self.assertEqual(self.video.targets(self.cfg.teacher.annotation), list(range(0, 420, 5)))
        self.assertEqual(
            self.video.targets(self.cfg.teacher.annotation, range(7, 15, 3)), [7, 10, 13]
        )

    def test_invalid_and_short_inputs(self):
        for ids in ([], [1, 1], [5, 2], [420], [-1], [2.5], [True]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.video.targets(self.cfg.teacher.annotation, ids)
        self.video.timestamps = [0.0, 0.1]
        self.assertEqual([0, 1], self.video.context_indices(self.cfg.teacher.context))

    def test_overrides_are_recursive_and_strict(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "custom.yaml"
            file.write_text("teacher:\n  grid: {box: {width: 5}}\n  annotation: {stride: 5}")
            cfg = load_config(file, {"teacher": {"annotation": {"stride": 2}}})
            self.assertEqual(cfg.teacher.annotation.stride, 2)
            self.assertEqual(cfg.teacher.grid.box.width, 5)
            self.assertEqual(cfg.teacher.grid.box.color, (0, 255, 0))
            self.assertEqual(cfg.teacher.grid.cols, 16)
            for change in (
                {"teacher": {"grid": {"row": 7}}},
                {"teacher": {"gpu": "1,1"}},
                {"teacher": {"annotation": {"stride": 0}}},
            ):
                with self.assertRaises(ValueError):
                    load_config(file, change)
