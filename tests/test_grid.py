import unittest

import numpy as np
from PIL import Image

from egogap.config import load_config
from egogap.grid import Grid
from egogap.teacher import build_messages


class TestGrid(unittest.TestCase):
    def grid(self):
        return Grid(1280, 720, load_config().grid, 32)

    def test_native_coverage(self):
        grid = self.grid()
        mask = np.zeros((720, 1280), np.int16)
        self.assertEqual(grid.count, 144)
        for k in range(grid.count):
            cell = grid.cell(k)
            x, y, x1, y1 = cell["box"]
            self.assertEqual((cell["r"] - 1) * grid.cfg.cols + cell["c"] - 1, k)
            mask[y:y1, x:x1] += 1
        self.assertTrue((mask == 1).all())
        self.assertEqual(grid.model_size, (640, 352))

    def test_box_location_and_source_is_unchanged(self):
        grid = self.grid()
        original = Image.new("RGB", (1280, 720))
        k = grid.count - 1
        image = grid.query(original, k)
        self.assertEqual(original.getbbox(), None)
        self.assertEqual(grid.cell(k)["box"], [1200, 640, 1280, 720])
        self.assertGreater(image.getpixel((639, 351))[0], 180)
        self.assertEqual(image.getpixel((620, 335)), (0, 0, 0))

    def test_invalid_grid(self):
        for size in [(1281, 720), (1280, 721), (64, 36)]:
            with self.assertRaises(ValueError):
                Grid(*size, load_config().grid, 32)
        with self.assertRaises(IndexError):
            self.grid().cell(-1)

    def test_prompt_uses_task_and_native_grid(self):
        msg = build_messages("把两个积木叠起来", self.grid())
        content = msg[1]["content"]
        self.assertIn("把两个积木叠起来", str(content))
        self.assertNotIn("bottle", str(content))
        self.assertIn("16 by 9", str(content))
        self.assertEqual([x["type"] for x in content if x["type"] != "text"], ["video", "image"])
