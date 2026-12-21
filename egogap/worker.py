"""One model and a disjoint list of targets per local GPU."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .config import Config
from .grid import Grid
from .teacher import HindsightTeacher
from .video import Video
from .writer import atomic_text, read_json, save_frame, write_json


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


def run_worker(run, shard, teacher_cls=HindsightTeacher, status_dir=None):
    meta = read_json(run / "metadata.json")
    cfg = Config.model_validate(yaml.safe_load((run / "config.yaml").read_text()))
    video = Video(**{**meta["video"], "path": Path(meta["video"]["path"])})
    grid = Grid(video.width, video.height, cfg.grid, meta["model"]["factor"])
    context = np.load(run / "context" / "video.npy"), read_json(run / "context" / "sampling.json")
    jobs = read_json(run / "jobs.json")[shard]
    device, ids = jobs["gpu"], jobs["indices"]
    state_path = (status_dir or run) / f"worker-{shard}.json"
    state = {"gpu": device, "count": 0, "total": len(ids), "phase": "loading"}
    write_json(state_path, state)
    t = time.perf_counter()
    teacher = teacher_cls(cfg)
    teacher.prepare(context, read_json(run / "messages.json"))
    state.update(phase="annotating", model_load_s=time.perf_counter() - t)
    if shard == 0:
        atomic_text(run / "prompt.txt", teacher.prompt)
        write_json(run / "token_ids.json", teacher.letter_ids)
    for i, rgb, images, prep in batches(video.frames(ids), grid):
        if not state["count"] and cfg.inference.warmup:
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
        stats = save_frame(run, i, rgb, images, answers, grid, cfg, meta["fingerprint"], timing)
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


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]), int(sys.argv[2]), status_dir=Path(sys.argv[3]))
