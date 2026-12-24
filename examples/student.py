"""Fit a Student on Teacher run directories or predict a single frame."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from egogap import Student, load_config

from .robotwin_end_effector import load_mask, mask_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".yaml"))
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
        "--end-effector-mask", type=Path, help="Boolean .npy or clean50 episode .npz"
    )
    predict.add_argument("--output", required=True, type=Path, help="New output directory")

    args = parser.parse_args()
    if args.command == "train":
        with Student(config=args.config, device=args.device) as student:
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
    cfg = load_config(args.config)
    mask = None
    if cfg.end_effector.enabled:
        path = args.end_effector_mask or mask_path(args.source)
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
