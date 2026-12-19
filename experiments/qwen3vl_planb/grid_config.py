"""Parameterized native-aspect grid configuration and geometric sanity validation.

Replaces fixed square letterbox padding (1280x1280 with 96 wasted padding cells)
with native-resolution grids driven by a single YAML/JSON config or CLI args.
For 1280x720 (16:9), exact square-cell grids include:
  - 16 x 9  (80x80 px/cell, 144 cells — exact 1:1 cell aspect, 0 padding!)
  - 32 x 18 (40x40 px/cell, 576 cells — exact 1:1 cell aspect, 0 padding!)
  - 32 x 8  (40x90 px/cell, 256 cells — allowed with non-square aspect warning)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import List, Optional, Tuple
from PIL import Image, ImageDraw


@dataclass
class GridConfig:
    image_width: int = 1280
    image_height: int = 720
    grid_cols: int = 16
    grid_rows: int = 9
    pad_to_square: bool = False
    pad_color: str = '#444950'
    # Resize the rendered frame before sending to VLM while preserving native aspect ratio
    max_long_side: int = 640
    # Red-box visual cue styling (in original image coordinates)
    box_color: Tuple[int, int, int] = (255, 32, 32)
    box_width: int = 4
    # Sanity validation bounds
    min_cell_px: int = 24
    max_cell_aspect: float = 2.5
    max_cells_warn: int = 600
    require_exact_divisible: bool = False

    def validate(self) -> List[str]:
        """Validate geometric sanity; raise ValueError on hard errors, return soft warnings."""
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(f'Invalid image size: {self.image_width}x{self.image_height}')
        if self.grid_cols < 2 or self.grid_rows < 2:
            raise ValueError(f'Grid must be at least 2x2, got {self.grid_cols}x{self.grid_rows}')
        if self.box_width < 1:
            raise ValueError(f'box_width must be >= 1, got {self.box_width}')

        cw, ch = self.canvas_size
        cell_w = cw / self.grid_cols
        cell_h = ch / self.grid_rows
        if min(cell_w, cell_h) < self.min_cell_px:
            raise ValueError(
                f'Cell too small ({cell_w:.1f}x{cell_h:.1f}px < {self.min_cell_px}px). '
                f'Reduce grid_cols/grid_rows or increase resolution.'
            )
        if self.require_exact_divisible and (cw % self.grid_cols != 0 or ch % self.grid_rows != 0):
            raise ValueError(
                f'Canvas {cw}x{ch} is not evenly divisible by {self.grid_cols}x{self.grid_rows} '
                f'(cell={cell_w:.2f}x{cell_h:.2f}px).'
            )
        aspect = max(cell_w / cell_h, cell_h / cell_w)
        if aspect > self.max_cell_aspect:
            raise ValueError(
                f'Cell aspect ratio {aspect:.2f} ({cell_w:.1f}x{cell_h:.1f}px) exceeds '
                f'max_cell_aspect={self.max_cell_aspect}. Suggested square-cell grids for '
                f'{cw}x{ch}: {suggest_square_grids(cw, ch)}'
            )
        if self.max_long_side and self.max_long_side < 224:
            raise ValueError(f'max_long_side={self.max_long_side} is too small for VLM grounding.')

        warnings: List[str] = []
        if cw % self.grid_cols != 0 or ch % self.grid_rows != 0:
            warnings.append(
                f'Non-integer cell size ({cell_w:.2f}x{cell_h:.2f}px); boundaries use rounded integer edges.'
            )
        if abs(aspect - 1.0) > 0.05:
            warnings.append(
                f'Non-square cells ({cell_w:.1f}x{cell_h:.1f}px, aspect={aspect:.2f}:1). '
                f'Exact square-cell alternatives for {cw}x{ch}: {suggest_square_grids(cw, ch)}'
            )
        if self.num_valid_cells > self.max_cells_warn:
            warnings.append(
                f'High cell count ({self.num_valid_cells} > {self.max_cells_warn}): '
                f'consider sparse keyframe sampling or coarse-to-fine querying.'
            )
        # Check scaled red-box visibility after resize
        scale = self.model_size[0] / cw
        if self.box_width * scale < 1.2:
            warnings.append(
                f'Red box width {self.box_width}px scales to {self.box_width * scale:.2f}px '
                f'at model input {self.model_size}; recommend box_width >= {math.ceil(1.5 / scale)}.'
            )
        return warnings

    @property
    def canvas_size(self) -> Tuple[int, int]:
        if not self.pad_to_square:
            return (self.image_width, self.image_height)
        side = max(self.image_width, self.image_height)
        return (side, side)

    @property
    def pad_offsets(self) -> Tuple[int, int]:
        cw, ch = self.canvas_size
        return ((cw - self.image_width) // 2, (ch - self.image_height) // 2)

    @property
    def model_size(self) -> Tuple[int, int]:
        cw, ch = self.canvas_size
        if not self.max_long_side or max(cw, ch) == self.max_long_side:
            return (cw, ch)
        scale = self.max_long_side / max(cw, ch)
        # Round to multiples of 28 (Qwen3-VL ViT patch*merge stride = 14*2 = 28, or 32)
        w = max(28, int(round(cw * scale / 28)) * 28)
        h = max(28, int(round(ch * scale / 28)) * 28)
        return (w, h)

    def cell_box(self, r: int, c: int) -> Tuple[int, int, int, int]:
        """1-based (r, c) -> inclusive pixel box (x0, y0, x1, y1) on canvas."""
        cw, ch = self.canvas_size
        x0 = round((c - 1) * cw / self.grid_cols)
        x1 = round(c * cw / self.grid_cols) - 1
        y0 = round((r - 1) * ch / self.grid_rows)
        y1 = round(r * ch / self.grid_rows) - 1
        return (x0, y0, x1, y1)

    def is_valid_cell(self, r: int, c: int) -> bool:
        """True iff cell overlaps the real image region (always True when pad_to_square=False)."""
        if not self.pad_to_square:
            return True
        px, py = self.pad_offsets
        x0, y0, x1, y1 = self.cell_box(r, c)
        ix0, iy0 = max(x0, px), max(y0, py)
        ix1, iy1 = min(x1, px + self.image_width - 1), min(y1, py + self.image_height - 1)
        return ix1 >= ix0 and iy1 >= iy0

    @property
    def valid_cells(self) -> List[Tuple[int, int]]:
        return [
            (r, c)
            for r in range(1, self.grid_rows + 1)
            for c in range(1, self.grid_cols + 1)
            if self.is_valid_cell(r, c)
        ]

    @property
    def num_valid_cells(self) -> int:
        return len(self.valid_cells)

    def prepare_canvas(self, raw_img: Image.Image) -> Image.Image:
        im = raw_img.convert('RGB')
        if im.size != (self.image_width, self.image_height):
            raise ValueError(f'Image size {im.size} != config {(self.image_width, self.image_height)}')
        if not self.pad_to_square:
            return im
        cw, ch = self.canvas_size
        px, py = self.pad_offsets
        canvas = Image.new('RGB', (cw, ch), self.pad_color)
        canvas.paste(im, (px, py))
        return canvas

    def render_red_box(self, canvas: Image.Image, rc: Tuple[int, int]) -> Image.Image:
        im = canvas.copy()
        draw = ImageDraw.Draw(im)
        x0, y0, x1, y1 = self.cell_box(*rc)
        draw.rectangle([x0, y0, x1, y1], outline=tuple(self.box_color), width=self.box_width)
        target_size = self.model_size
        if im.size != target_size:
            im = im.resize(target_size, Image.BICUBIC)
        return im

    def to_dict(self) -> dict:
        d = asdict(self)
        d['canvas_size'] = list(self.canvas_size)
        d['model_size'] = list(self.model_size)
        d['cell_px'] = [round(self.canvas_size[0] / self.grid_cols, 2),
                        round(self.canvas_size[1] / self.grid_rows, 2)]
        d['num_valid_cells'] = self.num_valid_cells
        return d

    @classmethod
    def from_json(cls, path: Path) -> 'GridConfig':
        raw = json.loads(Path(path).read_text())
        if 'box_color' in raw:
            raw['box_color'] = tuple(raw['box_color'])
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in allowed})


def suggest_square_grids(w: int, h: int, min_px: int = 32, max_px: int = 160) -> List[str]:
    """Return exact square-cell (cols x rows) options for resolution w x h."""
    g = math.gcd(w, h)
    base_c, base_r = w // g, h // g
    opts = []
    k = 1
    while True:
        cols, rows = base_c * k, base_r * k
        cell = w / cols
        if cell < min_px:
            break
        if cell <= max_px and w % cols == 0 and h % rows == 0:
            opts.append(f'{cols}x{rows} ({int(cell)}px, {cols*rows} cells)')
        k += 1
    return opts


if __name__ == '__main__':
    print('Suggestions for 1280x720:', suggest_square_grids(1280, 720))
    for cols, rows in [(16, 9), (32, 18), (32, 8)]:
        cfg = GridConfig(1280, 720, cols, rows, pad_to_square=False)
        warns = cfg.validate()
        print(f'Grid {cols}x{rows}: {cfg.to_dict()["cell_px"]} px, '
              f'valid={cfg.num_valid_cells}, model_size={cfg.model_size}, warnings={warns}')
