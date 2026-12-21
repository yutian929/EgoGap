"""Export a portable HTML inspector and two MP4s. No vLLM import or GPU needed."""

import argparse
import base64
import io
import json
import logging
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from ..config import Config
from ..video import Video, sha256
from ..writer import atomic_text, frame_dir, read_json
from .frame import palette, render
from .video import comparison, mp4

log = logging.getLogger("egogap")


def jpeg(image, width=704):
    image = image.copy()
    image.thumbnail((width, width))
    encoded = io.BytesIO()
    image.save(encoded, "JPEG", quality=81)
    return "data:image/jpeg;base64," + base64.b64encode(encoded.getvalue()).decode()


def rgb_frames(run, meta, cfg):
    if cfg.output.save_rgb:
        for i in meta["indices"]:
            with Image.open(frame_dir(run, i) / "rgb.jpg") as src:
                yield i, src.convert("RGB")
    else:
        v = Video(**{**meta["video"], "path": Path(meta["video"]["path"])})
        if sha256(v.path) != v.sha256:
            raise ValueError("Source video changed")
        yield from v.frames(meta["indices"])


def compact_cells(rows):
    return [
        [
            r["score"],
            list(r["probs"].values()) if r["probs"] else None,
            round(r["abcde_mass"], 6),
            r["error"],
            r["retries"],
        ]
        for r in rows
    ]


def export(run, meta, cfg, stats, summary):
    out = run / "visualization"
    out.mkdir(exist_ok=True)
    vis = cfg.visualization
    if not (vis.export_video or vis.export_html):
        return
    source = meta["video"]
    grid = read_json(run / "grid_config.json")
    w, h = grid["image_size"]
    thumb = (640, max(2, 2 * round(h * 320 / w)))
    even = (w + w % 2, h + h % 2)
    ids = meta["indices"]
    # Sparse output is a constant-rate preview. Original timestamps stay in the labels.
    fps = source["fps"] if len(ids) == 1 else source["fps"] * (len(ids) - 1) / (ids[-1] - ids[0])
    fps = max(fps, 0.1)
    summary["preview_fps"] = fps
    frames = []
    log.info("Exporting %d frames", len(ids))
    with ExitStack() as stack:
        if vis.export_video:
            overlay_out = stack.enter_context(mp4(out / "overlay.mp4", even, fps))
            compare_out = stack.enter_context(
                mp4(out / "comparison.mp4", (3 * thumb[0], thumb[1] + 60), fps)
            )
        for (i, rgb), stat in zip(rgb_frames(run, meta, cfg), stats, strict=True):
            d = frame_dir(run, i)
            if stat["frame"] != i:
                raise ValueError("Frame ordering mismatch")
            if vis.export_video:
                scores = np.load(d / "relevance.npy")
                heat, overlay = render(rgb, scores, vis)
                overlay_out(overlay if even == rgb.size else overlay.resize(even))
                compare_out(comparison(rgb, heat, overlay, stat, thumb))
            if vis.export_html:
                rows = [json.loads(s) for s in (d / "cells.jsonl").read_text().splitlines()]
                frames.append({"rgb": jpeg(rgb), "stats": stat, "cells": compact_cells(rows)})
    if vis.export_html:
        samples = meta["sampling"]["frames_indices"]
        context = np.load(run / "context" / "video.npy")
        data = {
            "instruction": meta["instruction"],
            "grid": grid,
            "fps": source["fps"],
            "source": Path(source["path"]).name,
            "model": cfg.model.path.name,
            "palette": palette(vis.colormap).tolist(),
            "alpha": vis.overlay_alpha,
            "context": [
                [i, jpeg(Image.fromarray(im), 184)] for i, im in zip(samples, context, strict=True)
            ],
            "stats": {k: v for k, v in summary.items() if k != "workers"},
            "frames": frames,
        }
        template = Path(__file__).with_name("template.html").read_text()
        blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        atomic_text(
            out / "report.html", template.replace("__EGOGAP_JSON__", blob.replace("<", "\\u003c"))
        )
    log.info("Exported %s", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    from ..pipeline import locked

    run = args.run.resolve(strict=True)
    with locked(run):
        logging.basicConfig(level=logging.INFO)
        meta = read_json(run / "metadata.json")
        cfg = Config.model_validate(yaml.safe_load((run / "config.yaml").read_text()))
        cfg.visualization.export_html = cfg.visualization.export_video = True
        stats = [read_json(frame_dir(run, i) / "stats.json") for i in meta["indices"]]
        export(run, meta, cfg, stats, read_json(run / "summary.json"))


if __name__ == "__main__":
    main()
