"""Parameterized native-resolution grid configuration and exact divisibility check.

Directly partitions native WxH images into grid_cols x grid_rows with ZERO padding
and ZERO aspect distortion. Hard-validates exact divisibility (W % cols == 0 and
H % rows == 0) plus basic pixel sanity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import List, Tuple
from PIL import Image, ImageDraw


@dataclass
class GridConfig:
    image_width: int = 1280
    image_height: int = 720
    grid_cols: int = 16
    grid_rows: int = 9
    # 等比缩放到 VLM 输入尺寸（保持原生纵横比不变形，0 表示不缩放）
    max_long_side: int = 640
    # 单格红框样式（原图坐标系）
    box_color: Tuple[int, int, int] = (255, 32, 32)
    box_width: int = 4
    # 单格最小像素边长保护（防止红框盖住整格）
    min_cell_px: int = 16

    def validate(self) -> List[str]:
        """Strict geometric validation: exact divisibility by grid_cols & grid_rows."""
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(f'Invalid image size: {self.image_width}x{self.image_height}')
        if self.grid_cols < 2 or self.grid_rows < 2:
            raise ValueError(f'Grid must be at least 2x2, got {self.grid_cols}x{self.grid_rows}')
        if self.box_width < 1:
            raise ValueError(f'box_width must be >= 1, got {self.box_width}')

        # 核心检验：图像宽、高必须能分别被 grid_cols、grid_rows 整除
        if self.image_width % self.grid_cols != 0:
            raise ValueError(
                f'image_width ({self.image_width}) is NOT evenly divisible by grid_cols ({self.grid_cols}). '
                f'Valid divisors of {self.image_width}: {valid_divisors(self.image_width, self.min_cell_px)}'
            )
        if self.image_height % self.grid_rows != 0:
            raise ValueError(
                f'image_height ({self.image_height}) is NOT evenly divisible by grid_rows ({self.grid_rows}). '
                f'Valid divisors of {self.image_height}: {valid_divisors(self.image_height, self.min_cell_px)}'
            )

        cw, ch = self.cell_size
        if min(cw, ch) < self.min_cell_px:
            raise ValueError(
                f'Cell size {cw}x{ch}px is smaller than min_cell_px={self.min_cell_px}.'
            )
        if self.max_long_side and self.max_long_side < 224:
            raise ValueError(f'max_long_side={self.max_long_side} is too small for VLM grounding.')

        warnings: List[str] = []
        scale = self.model_size[0] / self.image_width
        if self.box_width * scale < 1.2:
            warnings.append(
                f'box_width={self.box_width}px scales to {self.box_width * scale:.2f}px at '
                f'model_size={self.model_size}; recommend box_width >= {math.ceil(1.5 / scale)}.'
            )
        return warnings

    @property
    def cell_size(self) -> Tuple[int, int]:
        return (self.image_width // self.grid_cols, self.image_height // self.grid_rows)

    @property
    def model_size(self) -> Tuple[int, int]:
        w, h = self.image_width, self.image_height
        if not self.max_long_side or max(w, h) == self.max_long_side:
            return (w, h)
        scale = self.max_long_side / max(w, h)
        # 对齐到 28 的倍数（Qwen3-VL ViT patch*merge stride = 28）同时保持原纵横比
        mw = max(28, int(round(w * scale / 28)) * 28)
        mh = max(28, int(round(h * scale / 28)) * 28)
        return (mw, mh)

    @property
    def valid_cells(self) -> List[Tuple[int, int]]:
        return [(r, c) for r in range(1, self.grid_rows + 1) for c in range(1, self.grid_cols + 1)]

    @property
    def num_cells(self) -> int:
        return self.grid_rows * self.grid_cols

    def cell_box(self, r: int, c: int) -> Tuple[int, int, int, int]:
        """1-based (r, c) -> inclusive pixel box (x0, y0, x1, y1) on native WxH image."""
        cw, ch = self.cell_size
        return ((c - 1) * cw, (r - 1) * ch, c * cw - 1, r * ch - 1)

    def prepare_image(self, raw_img: Image.Image) -> Image.Image:
        im = raw_img.convert('RGB')
        if im.size != (self.image_width, self.image_height):
            raise ValueError(f'Image size {im.size} != config {(self.image_width, self.image_height)}')
        return im

    def render_red_box(self, img: Image.Image, rc: Tuple[int, int]) -> Image.Image:
        im = img.copy()
        draw = ImageDraw.Draw(im)
        x0, y0, x1, y1 = self.cell_box(*rc)
        draw.rectangle([x0, y0, x1, y1], outline=tuple(self.box_color), width=self.box_width)
        target_size = self.model_size
        if im.size != target_size:
            im = im.resize(target_size, Image.BICUBIC)
        return im

    def to_dict(self) -> dict:
        d = asdict(self)
        d['cell_size'] = list(self.cell_size)
        d['model_size'] = list(self.model_size)
        d['num_cells'] = self.num_cells
        return d

    @classmethod
    def from_json(cls, path: Path) -> 'GridConfig':
        raw = json.loads(Path(path).read_text())
        if 'box_color' in raw:
            raw['box_color'] = tuple(raw['box_color'])
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in allowed})


def valid_divisors(length: int, min_cell_px: int = 16) -> List[int]:
    return [n for n in range(2, length // min_cell_px + 1) if length % n == 0]


if __name__ == '__main__':
    print('1280 divisors:', valid_divisors(1280))
    print('720  divisors:', valid_divisors(720))
    for cols, rows in [(16, 9), (32, 8), (32, 18), (32, 10)]:
        cfg = GridConfig(1280, 720, cols, rows)
        warns = cfg.validate()
        print(f'OK {cols}x{rows}: cell={cfg.cell_size}px, total={cfg.num_cells}, model={cfg.model_size}, warns={warns}')
    # Test invalid case (720 % 7 != 0)
    try:
        GridConfig(1280, 720, 16, 7).validate()
    except ValueError as e:
        print('Expected reject for 16x7:', e)
