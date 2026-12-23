"""One coordinate system: source-image boxes, exclusive right/bottom edges."""

from dataclasses import dataclass

from PIL import Image, ImageDraw

from .config import GridSettings


def divisors(length, minimum):
    return [n for n in range(2, length // minimum + 1) if length % n == 0]


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    cfg: GridSettings
    factor: int

    def __post_init__(self):
        g = self.cfg
        for size, n, axis in [(self.width, g.cols, "cols"), (self.height, g.rows, "rows")]:
            if size % n or size // n < g.min_cell_px:
                raise ValueError(
                    f"Invalid teacher.grid.{axis}={n} for {size}px. "
                    f"Allowed: {divisors(size, g.min_cell_px)}"
                )
        if 2 * self.box_width >= min(self.cell_size):
            raise ValueError("Grid outline would hide the entire query")
        if (
            min(self.model_size) < self.factor
            or min(w / n for w, n in zip(self.model_size, (g.cols, g.rows), strict=True)) < 3
        ):
            raise ValueError("Model resolution too small to distinguish cells")

    @property
    def cell_size(self):
        return self.width // self.cfg.cols, self.height // self.cfg.rows

    @property
    def box_width(self):
        # Roughly 10% of the shorter cell edge, capped at the original 4 px.
        return self.cfg.box.width or min(4, max(1, round(min(self.cell_size) / 10)))

    @property
    def model_size(self):
        scale = min(1, self.cfg.max_long_side / max(self.width, self.height))
        return tuple(
            round(dim * scale / self.factor) * self.factor for dim in (self.width, self.height)
        )

    @property
    def shape(self):
        return self.cfg.rows, self.cfg.cols

    @property
    def count(self):
        return self.cfg.cols * self.cfg.rows

    def cell(self, k):
        if not 0 <= k < self.count:
            raise IndexError(k)
        row, col = divmod(k, self.cfg.cols)
        w, h = self.cell_size
        return {
            "cell": f"r{row + 1:02}c{col + 1:02}",
            "r": row + 1,
            "c": col + 1,
            "box": [col * w, row * h, (col + 1) * w, (row + 1) * h],
        }

    def describe(self):
        settings = self.cfg.model_dump(mode="json")
        settings["box"]["width"] = self.box_width
        return {
            **settings,
            "image_size": [self.width, self.height],
            "cell_size": self.cell_size,
            "model_size": self.model_size,
            "factor": self.factor,
            "num_cells": self.count,
            "coordinates": "1-based row, column; 0-based xyxy exclusive end",
        }

    def query(self, frame, k):
        if frame.size != (self.width, self.height):
            raise ValueError(f"Unexpected frame size: {frame.size}")
        # Render in source coordinates before resampling, as in the original teacher.
        im = frame.copy()
        x0, y0, x1, y1 = self.cell(k)["box"]
        ImageDraw.Draw(im).rectangle(
            (x0, y0, x1 - 1, y1 - 1), outline=self.cfg.box.color, width=self.box_width
        )
        return im.resize(self.model_size, Image.Resampling.BICUBIC)
