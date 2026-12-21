"""Prepare, lock and verify one immutable run specification."""

import fcntl
import hashlib
import json
import logging
import platform
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version

import numpy as np
import yaml

from .config import ROOT
from .grid import Grid
from .teacher import build_messages, model_info
from .video import Video, sha256
from .visualization.frame import palette, strip_context
from .writer import atomic_text, read_json, write_json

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
