"""The run lifecycle: validate, prepare, annotate, verify, publish."""

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..writer import locked, read_json, write_json
from .checkpoints import assemble, complete
from .parallel import annotate
from .session import initialize, timestamp, verify_resume

log = logging.getLogger("egogap")


def summarize(stats):
    def avg(key):
        values = [s[key] for s in stats if s.get(key) is not None]
        return float(np.mean(values)) if values else None

    return {
        "frames": len(stats),
        "cells": sum(s["num_cells"] for s in stats),
        "valid": sum(s["valid_cells"] for s in stats),
        "invalid": sum(s["invalid_cells"] for s in stats),
        "retries": sum(s["retries"] for s in stats),
        "means": {
            key: avg(key)
            for key in (
                "prep_s",
                "infer_s",
                "total_frame_s",
                "write_s",
                "visualization_s",
                "cache_hit_ratio",
                "score_mean",
            )
        },
    }


@contextmanager
def run_log(run, level):
    # Leave the embedding application's root logger and handlers untouched.
    logger = logging.getLogger("egogap")
    previous = logger.level
    handler = logging.FileHandler(run / "run.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.setLevel(level)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous)


def execute(
    run,
    cfg,
    source=None,
    instruction=None,
    *,
    pool=None,
    context_ids=None,
    target_ids=None,
    end_effector_mask=None,
):
    started = time.perf_counter()
    with locked(run) as lock_fd, run_log(run, cfg.logging.level):
        log.info("Output %s", run)
        try:
            if source is not None:
                meta = initialize(
                    run,
                    cfg,
                    source,
                    instruction,
                    context_ids=context_ids,
                    target_ids=target_ids,
                    end_effector_mask=end_effector_mask,
                )
            else:
                meta = verify_resume(run, cfg)
            ids, fingerprint = meta["indices"], meta["fingerprint"]
            count = len(ids)
            shape = (cfg.teacher.grid.rows, cfg.teacher.grid.cols)
            pending = (
                ids if source else [i for i in ids if not complete(run, i, fingerprint, shape)]
            )
            log.info(
                "Video %dx%d  frames %d  context %d  grid %dx%d  targets %d  pending %d  GPUs %s",
                meta["video"]["width"],
                meta["video"]["height"],
                len(meta["video"]["pts"]),
                len(meta["sampling"]["frames_indices"]),
                *shape[::-1],
                count,
                len(pending),
                cfg.teacher.gpu,
            )
            if pending:
                # Atomic replacements on CPFS can invalidate handles in a concurrent reader.
                # Only the parent publishes progress to the persistent run directory.
                with TemporaryDirectory(prefix="egogap-status-", dir="/tmp") as folder:
                    peak, states = annotate(run, cfg, pending, count, lock_fd, Path(folder), pool)
            else:
                previous = (
                    read_json(run / "summary.json") if (run / "summary.json").exists() else {}
                )
                states = previous.get("workers", [])
                peak = previous.get("peak_gpu_mib", {})
            log.info("Verifying per-frame checksums and assembling labels")
            write_json(
                run / "progress.json", {"phase": "exporting", "completed": count, "total": count}
            )
            stats = assemble(run, ids, cfg, fingerprint)
            summary = {
                **summarize(stats),
                "peak_gpu_mib": peak,
                "workers": states,
                "run_s_before_export": time.perf_counter() - started,
                "processed_this_run": len(pending),
            }
            if cfg.visualization.enabled:
                from ..visualization.report import export

                export(run, meta, cfg, stats, summary)
            summary.update(ended=timestamp(), wall_s=time.perf_counter() - started)
            if pending or not (run / "summary.json").exists():
                write_json(run / "summary.json", summary)
            write_json(
                run / "progress.json",
                {
                    "phase": "complete",
                    "completed": count,
                    "total": count,
                    "updated": timestamp(),
                    "invalid_cells": summary["invalid"],
                },
            )
            log.info(
                "Done. %d valid, %d invalid. Results in %s",
                summary["valid"],
                summary["invalid"],
                run,
            )
        except BaseException:
            log.exception("Stopped. Resume saved progress with egogap.resume(path).")
            path = run / "progress.json"
            state = read_json(path) if path.exists() else {}
            write_json(path, {**state, "phase": "interrupted", "updated": timestamp()})
            raise
