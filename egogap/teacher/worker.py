"""One model and a disjoint list of targets per local GPU."""

import json
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..config import RunConfig
from ..grid import Grid
from ..video import Video
from ..writer import atomic_text, read_json, write_json
from .checkpoints import save_frame
from .model import HindsightTeacher


def prepare(grid, frame, pool):
    t = time.perf_counter()
    images = list(pool.map(lambda k: grid.query(frame, k), range(grid.count)))
    return images, time.perf_counter() - t


def batches(frames, grid):
    # One frame of lookahead bounds RAM while overlapping rendering and GPU work.
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(1) as producer:
        current = None
        for idx, frame in frames:
            if current is None:
                current = idx, frame, producer.submit(prepare, grid, frame, pool)
                continue
            prev, rgb, job = current
            current = idx, frame, producer.submit(prepare, grid, frame, pool)
            yield prev, rgb, *job.result()
        if current is not None:
            idx, frame, job = current
            yield idx, frame, *job.result()


def run_worker(run, shard, teacher_cls=HindsightTeacher, status_dir=None, *, teacher=None):
    meta = read_json(run / "metadata.json")
    cfg = RunConfig.from_run(run)
    video = Video.from_metadata(meta["video"], run)
    grid = Grid(video.width, video.height, cfg.teacher.grid, meta["model"]["factor"])
    context = np.load(run / "context" / "video.npy"), meta["sampling"]
    jobs = read_json(run / "jobs.json")[shard]
    device, ids = jobs["gpu"], jobs["indices"]
    if cfg.end_effector.enabled:
        masks = np.load(run / "end_effector_mask.npy", mmap_mode="r")
        # Shards and resumed jobs may contain only a subset of the stored targets.
        mask_rows = {index: row for row, index in enumerate(meta["indices"])}
    state_path = (status_dir or run) / f"worker-{shard}.json"
    state = {"gpu": device, "count": 0, "total": len(ids), "phase": "loading"}
    write_json(state_path, state)
    t = time.perf_counter()
    if teacher is None:
        teacher = teacher_cls(cfg)
    teacher.prepare(context, read_json(run / "messages.json"))
    state.update(phase="annotating", model_load_s=time.perf_counter() - t)
    if shard == 0:
        atomic_text(run / "prompt.txt", teacher.prompt)
        write_json(run / "token_ids.json", teacher.letter_ids)
    for i, rgb, images, prep in batches(video.frames(ids), grid):
        if not state["count"]:
            t = time.perf_counter()
            state["warmup"] = teacher.predict(images[:1])[0]
            state["warmup_s"] = time.perf_counter() - t
        t = time.perf_counter()
        answers = teacher.predict(images)
        timing = {
            "prep_s": prep,
            "infer_s": time.perf_counter() - t,
            "timestamp_s": video.timestamps[i],
            "pts": video.pts[i],
            "gpu": device,
        }
        stats = save_frame(
            run,
            i,
            rgb,
            images,
            answers,
            grid,
            cfg,
            meta["fingerprint"],
            timing,
            end_effector_mask=masks[mask_rows[i]] if cfg.end_effector.enabled else None,
        )
        state.update(count=state["count"] + 1, last=stats)
        write_json(state_path, state)
        print(
            f"GPU {device} frame {i:06} valid={stats['valid_cells']}/{grid.count} "
            f"mean={stats['score_mean']} prep={prep:.2f}s infer={stats['infer_s']:.2f}s "
            f"total={stats['total_frame_s']:.2f}s",
            flush=True,
        )
    state["phase"] = "done"
    write_json(state_path, state)
    return teacher


def serve(channel):
    teacher = None
    while True:
        payload, fds, _, _ = socket.recv_fds(channel, 65536, 2)
        if not payload:
            return
        lock, log = fds
        try:
            os.dup2(log, 1)
            os.dup2(log, 2)
            run, shard, folder = json.loads(payload)
            # Only the input and target frames change across calls on one Teacher instance.
            teacher = run_worker(Path(run), shard, status_dir=Path(folder), teacher=teacher)
        finally:
            os.close(log)
            os.close(lock)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        serve(channel)
