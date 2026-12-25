"""Fit a Student on Teacher run directories or predict a single frame."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import load_student_config
from ..end_effector import load_mask
from .api import Student
from .registry import MODELS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m egogap.student", description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional EgoGap YAML file")
    parser.add_argument("--model", choices=MODELS, help="Override student.model")
    parser.add_argument("--device", help="Override student.device, e.g. cpu or cuda:0")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train")
    train.add_argument("runs", nargs="+", type=Path, help="Completed Teacher directories")
    train.add_argument("--validation", nargs="+", type=Path)
    train.add_argument("--output", required=True, type=Path, help="New checkpoint file")

    predict = commands.add_parser("predict")
    predict.add_argument("source", type=Path, help="An RGB image or Teacher input.npy")
    predict.add_argument("--frame", type=int, default=0, help="Frame number in input.npy")
    predict.add_argument("--instruction", help="Optional for single-instruction checkpoints")
    predict.add_argument("--checkpoint", type=Path, help="Override student.checkpoint")
    predict.add_argument(
        "--end-effector-mask", type=Path, help="Boolean .npy or time-aligned envelope .npz"
    )
    predict.add_argument("--output", required=True, type=Path, help="New output directory")

    args = parser.parse_args(argv)
    cfg = load_student_config(args.config, {"model": args.model} if args.model else None)
    if args.command == "train":
        with Student(config=cfg, device=args.device) as student:
            stats = student.fit(args.runs, validation=args.validation, output=args.output)
        print(json.dumps(stats, indent=2))
        return

    if args.source.suffix.lower() == ".npy":
        frames = np.load(args.source, mmap_mode="r", allow_pickle=False)
        if frames.ndim != 4 or not 0 <= args.frame < len(frames):
            parser.error("Expected [T,H,W,3] input.npy and a valid source frame number")
        rgb = frames[args.frame]
    else:
        with Image.open(args.source) as image:
            rgb = np.array(image.convert("RGB"))
    mask = None
    if args.end_effector_mask and not cfg.end_effector.enabled:
        parser.error("Enable end_effector.preprocessing in --config to use --end-effector-mask")
    if cfg.end_effector.enabled:
        path = args.end_effector_mask
        if path is None:
            parser.error("End-effector preprocessing requires --end-effector-mask")
        mask = load_mask(path)
        if mask.ndim == 3:
            if not 0 <= args.frame < len(mask):
                parser.error("No end-effector mask for the requested source frame")
            if args.source.suffix.lower() == ".npy" and len(mask) != len(frames):
                parser.error("Expected one mask per source frame")
            mask = mask[args.frame]
    with Student(config=cfg, device=args.device, checkpoint=args.checkpoint) as student:
        result = student.predict(rgb, args.instruction, end_effector_mask=mask)
    args.output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(result.rgb).save(args.output / "rgb.png")
    np.save(args.output / "relevance.npy", result.relevance)
    print(args.output, result.rgb.shape, result.relevance.shape)


if __name__ == "__main__":
    main()
