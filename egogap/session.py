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
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import yaml

from .config import PACKAGE
from .end_effector import check_mask
from .grid import Grid
from .teacher import build_messages, model_info, processor_path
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


def teacher_snapshot(cfg):
    """Only persist annotation settings. Pin the resolved path for workers and resume."""
    params = cfg.model_dump(mode="json", exclude={"student"})
    params["teacher"].update(model=str(cfg.teacher.model_path), **cfg.teacher.scheduler_limits)
    return params


def signature(cfg, meta, messages):
    params = teacher_snapshot(cfg)
    params["teacher"].pop("gpu")
    params.pop("logging")
    # Preserve fingerprints of existing runs. Enabled runs also pin the
    # exact, target-aligned mask so resume cannot silently use another exposure.
    if not cfg.end_effector.enabled:
        params.pop("end_effector")
    else:
        if cfg.end_effector.preprocessing == "inherit":
            # Preserve the fingerprint of runs saved with the old boolean switch.
            params["end_effector"].pop("preprocessing")
            params["end_effector"]["enabled"] = True
        params["end_effector"]["sha256"] = meta["end_effector_sha256"]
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
    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    root = PACKAGE.parent
    commit = None
    if (root / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "python": platform.python_version(),
        "git": commit,
        "packages": {
            name: installed(name)
            for name in (
                "egogap",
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
        "source": {str(p.relative_to(root)): sha256(p) for p in sorted(PACKAGE.rglob("*.py"))},
    }


def initialize(
    run, cfg, source, instruction, *, context_ids=None, target_ids=None, end_effector_mask=None
):
    info = model_info(cfg.teacher.model_path)
    info["config_sha256"] = sha256(cfg.teacher.model_path / "config.json")
    info["processor_sha256"] = sha256(processor_path(cfg.teacher.model_path))
    if cfg.visualization.enabled:
        palette(cfg.visualization.colormap)
    video = source if isinstance(source, Video) else Video.inspect(source)
    log.info("Inspecting %s", video.path)
    ids = video.targets(cfg.teacher.annotation, target_ids)
    if cfg.end_effector.enabled:
        check_mask(end_effector_mask, (video.count, video.height, video.width))
        np.save(run / "end_effector_mask.npy", end_effector_mask[ids], allow_pickle=False)
    grid = Grid(video.width, video.height, cfg.teacher.grid, info["factor"])
    # Record automatic choices on this run's private copy before computing its signature.
    cfg.teacher.grid.box.width = grid.box_width
    cfg.teacher.inference.batch_size = cfg.teacher.inference.batch_size or grid.count
    context, sampling = video.context(cfg.teacher.context, indices=context_ids)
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
        "video": {
            **asdict(video),
            "path": video.path.name if video.kind == "rgb" else str(video.path),
        },
        "model": info,
        "sampling": sampling,
        "indices": ids,
        "environment": environment(),
        "context_sha256": sha256(directory / "video.npy"),
    }
    if cfg.end_effector.enabled:
        meta["end_effector_sha256"] = sha256(run / "end_effector_mask.npy")
    meta["fingerprint"] = signature(cfg, meta, messages)
    teacher = teacher_snapshot(cfg)
    atomic_text(run / "config.yaml", yaml.safe_dump(teacher, sort_keys=False))
    write_json(run / "grid_config.json", grid.describe())
    write_json(run / "messages.json", messages)
    write_json(run / "metadata.json", meta)
    return meta


def verify_resume(run, cfg):
    meta = read_json(run / "metadata.json")
    messages = read_json(run / "messages.json")
    if (
        (
            cfg.end_effector.enabled
            and (
                not (run / "end_effector_mask.npy").is_file()
                or sha256(run / "end_effector_mask.npy") != meta.get("end_effector_sha256")
            )
        )
        or signature(cfg, meta, messages) != meta["fingerprint"]
        or sha256(run / meta["video"]["path"]) != meta["video"]["sha256"]
        or sha256(run / "context" / "video.npy") != meta["context_sha256"]
        or read_json(run / "context" / "sampling.json") != meta["sampling"]
        or sha256(cfg.teacher.model_path / "config.json") != meta["model"]["config_sha256"]
        or sha256(processor_path(cfg.teacher.model_path)) != meta["model"]["processor_sha256"]
    ):
        raise ValueError(
            "Run inputs/configuration changed. Restore the originals or start a new run."
        )
    return meta
