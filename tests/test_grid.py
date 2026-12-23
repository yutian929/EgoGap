import unittest

import numpy as np
from PIL import Image

from egogap.config import load_config
from egogap.grid import Grid
from egogap.teacher import build_messages


class TestGrid(unittest.TestCase):
    def grid(self):
        return Grid(1280, 720, load_config().teacher.grid, 32)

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
        r, g, b = image.getpixel((639, 351))
        self.assertGreater(g, 180)
        self.assertEqual((r, b), (0, 0))
        self.assertEqual(image.getpixel((620, 335)), (0, 0, 0))

    def test_outline_scales_with_source_cells_without_changing_defaults(self):
        settings = load_config({"teacher": {"grid": {"rows": 12}}}).teacher.grid
        for size, width in [((320, 240), 2), ((640, 480), 4), ((1280, 960), 4)]:
            grid = Grid(*size, settings, 32)
            self.assertEqual(grid.describe()["box"]["width"], width)
            self.assertIsNone(settings.box.width)
        grid = Grid(320, 240, settings, 32)
        query = grid.query(Image.new("RGB", (320, 240)), 0)
        self.assertEqual(query.getpixel((1, 10)), (0, 255, 0))
        self.assertEqual(query.getpixel((2, 10)), (0, 0, 0))
        settings.box.width = 3
        self.assertEqual(grid.box_width, 3)
        settings.box.width = 10
        with self.assertRaisesRegex(ValueError, "outline"):
            Grid(320, 240, settings, 32)

    def test_configured_box_and_prompt_agree(self):
        for value, rgb, word in [
            ("green", (0, 255, 0), "green"),
            ("Blue", (0, 0, 255), "blue"),
            ("#00Ff00", (0, 255, 0), "green"),
            ([255, 255, 0], (255, 255, 0), "yellow"),
            ([12, 99, 201], (12, 99, 201), "RGB(12, 99, 201)"),
        ]:
            with self.subTest(value=value):
                cfg = load_config(overrides={"teacher": {"grid": {"box": {"color": value}}}})
                grid = Grid(512, 288, cfg.teacher.grid, 32)
                image = grid.query(Image.new("RGB", (512, 288)), 17)
                self.assertEqual(image.getpixel((32, 32)), rgb)
                self.assertEqual(image.getpixel((42, 42)), (0, 0, 0))
                self.assertEqual(grid.describe()["box"]["color"], list(rgb))
                msg = str(build_messages("Pick up the bowl.", grid))
                self.assertIn(f"thin {word} rectangle", msg)
                self.assertIn(f"ignoring the {word} outline", msg)
                self.assertNotIn("{box_color}", msg)

    def test_invalid_box_color(self):
        for value in ["unknown", "#00zz00", [0, 256, 0], [0, 255]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(overrides={"teacher": {"grid": {"box": {"color": value}}}})

    def test_invalid_grid(self):
        for size in [(1281, 720), (1280, 721), (64, 36)]:
            with self.assertRaises(ValueError):
                Grid(*size, load_config().teacher.grid, 32)
        with self.assertRaises(IndexError):
            self.grid().cell(-1)

    def test_prompt_uses_task_and_native_grid(self):
        msg = build_messages("把两个积木叠起来", self.grid())
        content = msg[1]["content"]
        self.assertIn("把两个积木叠起来", str(content))
        self.assertNotIn("bottle", str(content))
        self.assertIn("16 by 9", str(content))
        self.assertEqual([x["type"] for x in content if x["type"] != "text"], ["video", "image"])
