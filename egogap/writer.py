"""Durable frame checkpoints and reproducible, ordered label assembly."""

import errno
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .end_effector import end_effector_cells
from .scoring import ANSWERS
from .video import sha256
from .visualization.frame import preview, query_examples


def read_json(path):
    attempt = 0
    while True:
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            if exc.errno != errno.ESTALE or attempt == 4:
                raise
            time.sleep(0.05 * (2**attempt))
            attempt += 1


def atomic_text(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def save_npy(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.save(out, data, allow_pickle=False)
    tmp.replace(path)


def frame_dir(run, index):
    return run / "frames" / f"{index:06}"


def complete(run, index, fingerprint, shape):
    directory = frame_dir(run, index)
    try:
        marker = read_json(directory / "done.json")
        if marker["fingerprint"] != fingerprint or marker["frame"] != index:
            return False
        for name, digest in marker["sha256"].items():
            if sha256(directory / name) != digest:
                return False
        stats = read_json(directory / "stats.json")
        return (
            stats["frame"] == index
            and stats["num_cells"] == int(np.prod(shape))
            and {"stats.json", "relevance.npy", "valid_mask.npy", "cells.jsonl"}
            <= marker["sha256"].keys()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_frame(
    run, index, rgb, images, answers, grid, cfg, fingerprint, timing, *, end_effector_mask=None
):
    start = time.perf_counter()
    directory = frame_dir(run, index)
    tmp = directory.with_name("." + directory.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    records = [{"frame": index, **grid.cell(k), **answer} for k, answer in enumerate(answers)]
    scores = np.array([r["score"] for r in records], dtype=np.float32).reshape(grid.shape)
    if cfg.end_effector.enabled:
        cells = end_effector_cells(
            end_effector_mask, grid.shape, margin_px=cfg.end_effector.margin_px
        )
        np.save(tmp / "end_effector_cells.npy", cells)
        np.save(tmp / "raw_relevance.npy", scores)
        scores[cells] = 1.0
        for k in np.flatnonzero(cells):
            record = records[k]
            record.update(
                end_effector=True,
                raw_score=record["score"],
                raw_valid=record["valid"],
                raw_error=record["error"],
                score=1.0,
                valid=True,
                error=None,
            )
    valid = np.isfinite(scores)
    ids = np.flatnonzero(valid)
    best = sorted(ids.tolist(), key=lambda k: -records[k]["score"])[:5]
    cached = sum(r["num_cached_tokens"] or 0 for r in records)
    tokens = sum(r["prompt_tokens"] for r in records)
    stats = {
        **timing,
        "frame": index,
        "num_cells": grid.count,
        "valid_cells": int(valid.sum()),
        "invalid_cells": int((~valid).sum()),
        "retries": sum(x["retries"] for x in records),
        "cache_hit_ratio": cached / tokens if tokens else None,
        "min_abcde_mass": min(x["abcde_mass"] for x in records),
        "score_mean": round(float(scores[valid].mean()), 5) if len(ids) else None,
        "score_max": round(float(scores[valid].max()), 5) if len(ids) else None,
        "top5": [[records[k]["cell"], records[k]["score"]] for k in best],
    }
    with (tmp / "cells.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    np.save(tmp / "relevance.npy", scores)
    np.save(tmp / "valid_mask.npy", valid)
    if cfg.output.save_rgb:
        rgb.save(tmp / "rgb.jpg", quality=94)
    vis = cfg.visualization
    before_vis = time.perf_counter()
    if vis.enabled:
        if vis.save_frame_preview:
            preview(rgb, scores, vis, stats, tmp / "preview.jpg")
        if vis.save_all_queries or vis.save_query_examples:
            (tmp / "queries").mkdir()
            for k in range(grid.count) if vis.save_all_queries else query_examples(records):
                images[k].save(tmp / "queries" / (records[k]["cell"] + ".png"))
    stats["visualization_s"] = time.perf_counter() - before_vis
    stats["write_s"] = before_vis - start
    stats["total_frame_s"] = stats["prep_s"] + stats["infer_s"] + time.perf_counter() - start
    write_json(tmp / "stats.json", stats)
    digests = {str(p.relative_to(tmp)): sha256(p) for p in tmp.rglob("*") if p.is_file()}
    write_json(tmp / "done.json", {"fingerprint": fingerprint, "frame": index, "sha256": digests})
    if directory.exists():
        # Preserve corrupt or interrupted checkpoints for diagnosis.
        directory.rename(directory.with_name(f".{index:06}.invalid-{time.time_ns()}"))
    tmp.rename(directory)
    return stats


def assemble(run, ids, cfg, fingerprint):
    out = run / "labels"
    out.mkdir(exist_ok=True)
    stats, scores, masks, probs = [], [], [], []
    raw_scores, projections = [], []
    shape = (cfg.teacher.grid.rows, cfg.teacher.grid.cols)
    for i in ids:
        d = frame_dir(run, i)
        if not complete(run, i, fingerprint, shape):
            raise OSError(f"Missing or damaged checkpoint at frame {i}. Resume to repair it.")
        stats.append(read_json(d / "stats.json"))
        a, b = np.load(d / "relevance.npy"), np.load(d / "valid_mask.npy")
        if a.shape != shape or not np.array_equal(np.isfinite(a), b):
            raise ValueError(f"Invalid mask at frame {i}")
        scores.append(a)
        masks.append(b)
        raw = a
        if cfg.end_effector.enabled:
            raw = np.load(d / "raw_relevance.npy")
            cells = np.load(d / "end_effector_cells.npy")
            if (
                raw.shape != shape
                or cells.shape != shape
                or cells.dtype != np.bool_
                or not np.array_equal(a, np.where(cells, 1.0, raw), equal_nan=True)
            ):
                raise ValueError(f"End-effector label mismatch at frame {i}")
            raw_scores.append(raw)
            projections.append(cells)
        if cfg.output.save_probabilities:
            k = len(ANSWERS)
            rows = [json.loads(s) for s in (d / "cells.jsonl").read_text().splitlines()]
            p = np.array(
                [
                    [x["probs"][c] for c in ANSWERS]
                    if x.get("raw_valid", x["valid"])
                    else [np.nan] * k
                    for x in rows
                ],
                dtype=np.float32,
            ).reshape(*shape, k)
            if not np.allclose(p[..., ANSWERS.index("Yes")], raw, atol=1e-6, equal_nan=True):
                raise ValueError(f"Probability mismatch at frame {i}")
            probs.append(p)
    save_npy(out / "relevance.npy", np.stack(scores))
    save_npy(out / "valid_mask.npy", np.stack(masks))
    if projections:
        save_npy(out / "raw_relevance.npy", np.stack(raw_scores))
        save_npy(out / "end_effector_cells.npy", np.stack(projections))
    save_npy(out / "frame_indices.npy", np.array(ids, dtype=np.int64))
    save_npy(out / "timestamps.npy", np.array([s["timestamp_s"] for s in stats], dtype=np.float64))
    if probs:
        save_npy(out / "probabilities.npy", np.stack(probs))
    return stats
