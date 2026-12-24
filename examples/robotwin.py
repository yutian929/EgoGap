"""Run python -m examples.robotwin to preview sampling, --output to label, --fit to train."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Direct script invocation also needs the checkout's experiments package.
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from egogap import Student, Teacher
from experiments.robotwin import data
from experiments.robotwin.cli import parse_args, preview, save_selection
from experiments.robotwin.end_effector import load_mask

# Keep the original reader names for archived clean50 scripts.
ROOT, DATA, CONFIG = data.ROOT, data.DATA, data.CONFIG
decode_rgb, episode_fps, read_arms = data.decode_rgb, data.episode_fps, data.read_arms
episode_inputs, read_episode = data.episode_inputs, data.read_episode


def main(argv=None):
    args, cfg = parse_args(argv)
    if args.output is None:
        preview(args, cfg)
        return

    inputs = episode_inputs(
        cfg.teacher.context, args.root, args.episode, index=args.index, fps=args.fps
    )
    masks = load_mask(args.end_effector_mask) if cfg.end_effector.enabled else None
    with Teacher(config=cfg, gpu=args.gpu) as teacher:
        result = teacher.annotate(
            **inputs, end_effector_mask=masks, target_frames=args.targets, output=args.output
        )
    save_selection(
        args.episode, cfg.teacher.context, inputs["fps"], result.context_indices, result.path
    )
    if masks is not None:
        np.save(result.path / "processed_rgb.npy", result.render_rgb())

    if args.fit:
        # A short example. Real training can combine many independent Teacher runs.
        frame = result.frame_indices[0]
        with Student(config=cfg, device=args.device) as student:
            student.fit(result, output=result.path / "student.pt")
            prediction = student.predict(
                inputs["frames"][frame],
                inputs["instruction"],
                end_effector_mask=None if masks is None else masks[frame],
            )
        Image.fromarray(prediction.rgb).save(result.path / "student_rgb.png")
        np.save(result.path / "student_relevance.npy", prediction.relevance)


if __name__ == "__main__":
    main()
