"""Public CLI. An explicit --output creates a new directory, never reuses one."""

import argparse
import re
from datetime import datetime
from pathlib import Path

import yaml

from .config import Config, load_config
from .pipeline import execute


def parser():
    p = argparse.ArgumentParser(description="EgoGap · offline Qwen3-VL hindsight teacher")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", type=Path, help="Input RGB video")
    group.add_argument("--resume", type=Path, help="Resume a run with its saved settings")
    p.add_argument("--instruction", help="Task instruction, required with --video")
    p.add_argument("--config", type=Path, help="Partial YAML override")
    p.add_argument("--gpu", help="GPU ID or comma-separated IDs, e.g. 0,1")
    p.add_argument("--frames", type=int, nargs="+", help="Ascending, zero-based target frames")
    p.add_argument("--output", type=Path, help="New output directory (default: automatic)")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.resume is not None:
        if any(x is not None for x in (args.config, args.frames, args.output, args.instruction)):
            p.error("--resume only accepts --gpu as an override")
        run = args.resume.resolve(strict=True)
        cfg = Config.model_validate(yaml.safe_load((run / "config.yaml").read_text()))
        if args.gpu is not None:
            cfg.model.gpu = args.gpu
        execute(run, cfg)
        return
    if not args.instruction or not args.instruction.strip():
        p.error("Provide a non-empty --instruction")
    if not args.video.is_file():
        p.error(f"File not found: {args.video}")
    overrides = {}
    if args.gpu is not None:
        overrides["model"] = {"gpu": args.gpu}
    if args.frames is not None:
        overrides["annotation"] = {"frames": args.frames}
    cfg = load_config(args.config, overrides)
    stem = re.sub(r"[^\w.-]+", "_", args.video.stem)[:60]
    run = (args.output or cfg.output.root / f"{stem}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    if run.exists():
        p.error(f"Output already exists: {run}. Use --resume or select a new path.")
    run.mkdir(parents=True, exist_ok=False)
    execute(run, cfg, args.video.resolve(), args.instruction.strip())


if __name__ == "__main__":
    main()
