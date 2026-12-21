"""The run lifecycle: validate, prepare, annotate, verify, publish."""

import fcntl
import hashlib
import json
import logging
import os
import platform
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from tqdm import tqdm

from .config import ROOT
from .grid import Grid
from .teacher import build_messages, model_info
from .video import Video, sha256
from .visualization.frame import palette, strip_context
from .writer import assemble, atomic_text, complete, read_json, write_json

log = logging.getLogger("egogap")


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def locked(run):
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Already running: {run}") from None
        yield lock.fileno()


def signature(cfg, meta, messages):
    params = cfg.model_dump(mode="json")
    params["model"].pop("gpu")
    params.pop("logging")
    data = [
        params,
        meta["video"],
        meta["instruction"],
        meta["model"],
        meta["indices"],
        meta["context_sha256"],
        meta["sampling"],
        messages,
    ]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def environment():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "python": platform.python_version(),
        "git": commit,
        "packages": {
            name: version(name)
            for name in (
                "av",
                "numpy",
                "pydantic",
                "Pillow",
                "torch",
                "transformers",
                "vllm",
                "matplotlib",
            )
        },
        "source": {
            str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "egogap").rglob("*.py"))
        },
    }


def initialize(run, cfg, source, instruction):
    info = model_info(cfg.model.path)
    info["config_sha256"] = sha256(cfg.model.path / "config.json")
    info["processor_sha256"] = sha256(cfg.model.path / "preprocessor_config.json")
    if cfg.visualization.enabled:
        palette(cfg.visualization.colormap)
    log.info("Inspecting %s", source)
    video = Video.inspect(source)
    ids = video.targets(cfg.annotation)
    grid = Grid(video.width, video.height, cfg.grid, info["factor"])
    context, sampling = video.context(cfg.context)
    messages = build_messages(instruction, grid)
    directory = run / "context"
    directory.mkdir()
    (run / "frames").mkdir()
    np.save(directory / "video.npy", context)
    write_json(directory / "sampling.json", sampling)
    if cfg.visualization.enabled:
        strip_context(directory, context, sampling["frames_indices"], ids, video.count)
    meta = {
        "created": timestamp(),
        "instruction": instruction,
        "video": {**asdict(video), "path": str(video.path)},
        "model": info,
        "sampling": sampling,
        "indices": ids,
        "environment": environment(),
        "context_sha256": sha256(directory / "video.npy"),
    }
    meta["fingerprint"] = signature(cfg, meta, messages)
    atomic_text(run / "config.yaml", yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
    write_json(run / "grid_config.json", grid.describe())
    write_json(run / "messages.json", messages)
    write_json(run / "metadata.json", meta)
    return meta


def verify_resume(run, cfg):
    meta = read_json(run / "metadata.json")
    messages = read_json(run / "messages.json")
    if (
        signature(cfg, meta, messages) != meta["fingerprint"]
        or sha256(meta["video"]["path"]) != meta["video"]["sha256"]
        or sha256(run / "context" / "video.npy") != meta["context_sha256"]
        or read_json(run / "context" / "sampling.json") != meta["sampling"]
        or sha256(cfg.model.path / "config.json") != meta["model"]["config_sha256"]
        or sha256(cfg.model.path / "preprocessor_config.json") != meta["model"]["processor_sha256"]
    ):
        raise ValueError(
            "Run inputs/configuration changed. Restore the originals or start a new run."
        )
    return meta


def gpu_memory(gpus):
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).splitlines()
        return {k: int(v) for row in rows for k, v in [row.split(",")] if k in gpus}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def annotate(run, cfg, pending, total, lock_fd, status_dir):
    gpus = cfg.model.gpu.split(",")[: len(pending)]
    jobs = [{"gpu": gpu, "indices": pending[k :: len(gpus)]} for k, gpu in enumerate(gpus)]
    write_json(run / "jobs.json", jobs)
    processes = []
    peak = {}
    last_sample = 0
    initial = total - len(pending)
    first_result = None
    previous = [0] * len(gpus)
    bar = tqdm(
        total=total,
        initial=initial,
        unit="frame",
        disable=not (cfg.logging.progress_bar and sys.stderr.isatty()),
    )
    try:
        for k, gpu in enumerate(gpus):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                HF_HUB_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                VLLM_WORKER_MULTIPROC_METHOD="spawn",
                OMP_NUM_THREADS="2",
            )
            with (run / f"gpu-{gpu}.log").open("a") as output:
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "egogap.worker",
                        str(run),
                        str(k),
                        str(status_dir),
                    ],
                    env=env,
                    cwd=ROOT,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(lock_fd,),
                )
            processes.append(p)
        last = -1
        while True:
            codes = [p.poll() for p in processes]
            for gpu, code in zip(gpus, codes):
                if code not in (0, None):
                    raise RuntimeError(
                        f"Worker on GPU {gpu} exited {code}. See {run}/gpu-{gpu}.log"
                    )
            states = []
            for k, gpu in enumerate(gpus):
                path = status_dir / f"worker-{k}.json"
                states.append(
                    read_json(path)
                    if path.exists()
                    else {"gpu": gpu, "count": 0, "phase": "loading"}
                )
            now = time.monotonic()
            if now - last_sample > 5:
                for gpu, mem in gpu_memory(gpus).items():
                    peak[gpu] = max(peak.get(gpu, 0), mem)
                last_sample = now
            done = initial + sum(s["count"] for s in states)
            if done != last or all(x == 0 for x in codes):
                updated = [s["last"] for s, old in zip(states, previous) if s["count"] > old]
                if first_result is None and updated:
                    first_result = now - max(s["infer_s"] for s in updated)
                eta = None
                if first_result is not None:
                    rate = (now - first_result) / (done - initial)
                    eta = (total - done) * rate
                previous = [s["count"] for s in states]
                write_json(
                    run / "progress.json",
                    {
                        "phase": "annotating",
                        "completed": done,
                        "total": total,
                        "updated": timestamp(),
                        "eta_s": eta,
                        "workers": states,
                        "peak_gpu_mib": peak,
                    },
                )
                for latest in updated:
                    log.info(
                        "%d/%d  frame %06d  valid %d/%d  prep %.2fs  infer %.2fs  ETA %.0fs",
                        done,
                        total,
                        latest["frame"],
                        latest["valid_cells"],
                        latest["num_cells"],
                        latest["prep_s"],
                        latest["infer_s"],
                        eta,
                    )
                bar.update(done - bar.n)
                last = done
            if all(x == 0 for x in codes):
                if done != total:
                    raise RuntimeError("Worker exited without finishing its assignment")
                for k, state in enumerate(states):
                    write_json(run / f"worker-{k}.json", state)
                return peak, states
            time.sleep(1)
    finally:
        bar.close()
        for p in processes:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for p in processes:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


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


def execute(run, cfg, source=None, instruction=None):
    started = time.perf_counter()
    with locked(run) as lock_fd:
        logging.basicConfig(
            level=cfg.logging.level,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(run / "run.log"), logging.StreamHandler()],
            force=True,
        )
        log.info("Output %s", run)
        try:
            meta = initialize(run, cfg, source, instruction) if source else verify_resume(run, cfg)
            ids, fingerprint = meta["indices"], meta["fingerprint"]
            count = len(ids)
            shape = (cfg.grid.rows, cfg.grid.cols)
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
                cfg.model.gpu,
            )
            if pending:
                # Atomic replacements on CPFS can invalidate handles in a concurrent reader.
                # Only the parent publishes progress to the persistent run directory.
                with TemporaryDirectory(prefix="egogap-status-", dir="/tmp") as folder:
                    peak, states = annotate(run, cfg, pending, count, lock_fd, Path(folder))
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
                from .visualization.report import export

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
            log.exception("Stopped. Completed frames remain available for --resume.")
            path = run / "progress.json"
            state = read_json(path) if path.exists() else {}
            write_json(path, {**state, "phase": "interrupted", "updated": timestamp()})
            raise
