"""Source-aligned visualization. The same [0,1] ramp is used for every frame."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache
def palette(name):
    from matplotlib import colormaps

    return colormaps[name](np.linspace(0, 1, 256), bytes=True)[:, :3].copy()


@lru_cache
def font(size=16):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def strip_context(directory, context, ids, targets, count):
    directory = Path(directory)
    (directory / "frames").mkdir(exist_ok=True)
    cols = min(4, len(ids))
    w, h = 256, 144
    rows = (len(ids) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w + 20, 102 + rows * (h + 26)), "#101720")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), f"Context: {len(ids)}   Targets: {len(targets)}", font=font())
    for y, frames, color in [(45, ids, "#ffaf4e"), (62, targets, "#40d3b0")]:
        draw.line((12, y, canvas.width - 12, y), fill="#445060")
        for i in frames:
            x = 12 + round((canvas.width - 24) * i / max(count - 1, 1))
            draw.line((x, y - 5, x, y + 5), fill=color, width=2)
    for k, (i, pixels) in enumerate(zip(ids, context, strict=True)):
        im = Image.fromarray(pixels)
        im.save(directory / "frames" / f"{i:06}.jpg", quality=93)
        im.thumbnail((w - 4, h - 4))
        x, y = 10 + k % cols * w, 82 + k // cols * (h + 26)
        canvas.paste(im, (x + (w - im.width) // 2, y + (h - im.height) // 2))
        draw.text((x + 4, y + h), f"#{i:06}", fill="#ffaf4e", font=font(14))
    canvas.save(directory / "contact_sheet.jpg", quality=94)


def render(rgb, scores, visual):
    colors = palette(visual.colormap)[np.rint(np.nan_to_num(scores) * 255).astype(np.uint8)]
    colors[~np.isfinite(scores)] = [113, 125, 139]
    heat = Image.fromarray(colors).resize(rgb.size, Image.Resampling.NEAREST)
    overlay = Image.blend(rgb, heat, visual.overlay_alpha)
    return heat, overlay


def preview(rgb, scores, visual, stats, path):
    heat, overlay = render(rgb, scores, visual)
    grid = rgb.copy()
    rows, cols = scores.shape
    d = ImageDraw.Draw(grid, "RGBA")
    for c in range(1, cols):
        x = c * rgb.width // cols
        d.line((x, 0, x, grid.height), fill=(16, 225, 225, 210), width=2)
    for r in range(1, rows):
        y = r * rgb.height // rows
        d.line((0, y, rgb.width, y), fill=(16, 225, 225, 210), width=2)
    w = 576
    h = round(w * rgb.height / rgb.width)
    out = Image.new("RGB", (2 * w + 36, 2 * h + 140), "#0c1520")
    d = ImageDraw.Draw(out)
    d.text(
        (12, 10),
        f"EgoGap    /    Frame {stats['frame']:06}    /    PTS {stats['timestamp_s']:.3f} s"
        f"      {cols} x {rows}    |    {stats['valid_cells']} valid",
        font=font(18),
    )
    for k, (im, title) in enumerate(
        [
            (rgb, "Original RGB"),
            (grid, "Source grid"),
            (heat, "Relevance   0 - 1"),
            (overlay, "Overlay"),
        ]
    ):
        x, y = 12 + (w + 12) * (k % 2), 42 + (h + 36) * (k // 2)
        d.text((x, y), title, fill="#99b6cd", font=font(16))
        out.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y + 23))
    bottom = out.height - 28
    ramp = Image.fromarray(palette(visual.colormap)[None, :, :]).resize((256, 12))
    out.paste(ramp, (36, bottom + 3))
    d.text((14, bottom), "0", font=font(14))
    d.text((300, bottom), "1", font=font(14))
    d.text(
        (346, bottom),
        f"Mean {stats['score_mean']}      Max {stats['score_max']}      "
        f"Inference {stats['infer_s']:.2f}s    |    Invalid cells in grey",
        font=font(15),
    )
    out.save(path, quality=91)


def query_examples(records):
    valid = [i for i, r in enumerate(records) if r["valid"]]
    if not valid:
        return [0]
    return sorted(
        {
            max(valid, key=lambda i: records[i]["score"]),
            min(valid, key=lambda i: records[i]["score"]),
            # A deterministic end-effector label may have no model entropy.
            max(valid, key=lambda i: records[i]["entropy"] or 0.0),
        }
    )
