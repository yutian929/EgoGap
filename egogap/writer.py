"""Shared file operations for run directories, including atomic writes on CPFS."""

import errno
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def locked(run):
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Already running: {run}") from None
        yield lock.fileno()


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
