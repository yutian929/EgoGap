"""Single-host frame sharding with one isolated model per GPU."""

import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress

from tqdm import tqdm

from .config import ROOT
from .session import timestamp
from .writer import read_json, write_json

log = logging.getLogger("egogap")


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


def start_worker(run, k, gpu, status_dir, lock_fd):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="2",
    )
    with (run / f"gpu-{gpu}.log").open("a") as output:
        return subprocess.Popen(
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
            processes.append(start_worker(run, k, gpu, status_dir, lock_fd))
        last = -1
        while True:
            codes = [p.poll() for p in processes]
            for gpu, code in zip(gpus, codes, strict=True):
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
                updated = [
                    s["last"] for s, old in zip(states, previous, strict=True) if s["count"] > old
                ]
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
                with suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
        for p in processes:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
