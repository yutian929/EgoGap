"""RoboTwin-specific options for the single examples.robotwin entry point."""

import argparse
import json
from pathlib import Path

from egogap import load_config
from egogap.config import load_teacher_config
from egogap.student.registry import MODELS

from .data import CONFIG, DATA, prepare_context, sample_hdf5
from .end_effector import MASKS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m examples.robotwin",
        description="Preview context frames, label one episode, or fit and run a Student.",
    )
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=DATA)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--episode", type=int, default=0)
    source.add_argument("--hdf5", type=Path, help="Preview a standalone HDF5 file (default 30 fps)")
    parser.add_argument("--fps", type=float, help="Override episode video timing")
    parser.add_argument("--index", type=int, default=7, help="Seen instruction index")
    parser.add_argument("-n", "--num-frames", type=int)
    parser.add_argument("--sampling", choices=("three_signal", "uniform"))
    parser.add_argument("--gpu", help="Teacher GPU IDs, e.g. 0,1")
    parser.add_argument("--end-effector", choices=("none", "grid", "dilate"))
    parser.add_argument("--end-effector-mask", type=Path, help="Boolean [T,H,W] NPY or clean50 NPZ")
    parser.add_argument("--targets", nargs="+", type=int, help="Frames to annotate (default all)")
    parser.add_argument("--output", type=Path, help="New run directory. Omit for CPU preview.")
    parser.add_argument("--visualize", action="store_true", help="Export Teacher report and videos")
    parser.add_argument(
        "--fit", action="store_true", help="Train on the run and predict its first target"
    )
    parser.add_argument("--device", help="Student device for --fit")
    parser.add_argument("--student-model", choices=MODELS, help="Override student.model for --fit")
    args = parser.parse_args(argv)
    if args.hdf5 and args.output:
        parser.error("--hdf5 only previews sampling. Use --root and --episode for annotation.")
    if not args.output and (args.fit or args.targets or args.visualize):
        parser.error("--fit, --targets and --visualize require --output")
    if args.device and not args.fit:
        parser.error("--device requires --fit")
    if args.student_model and not args.fit:
        parser.error("--student-model requires --fit")

    context = {
        k: v for k, v in vars(args).items() if k in ("sampling", "num_frames") and v is not None
    }
    teacher = {"context": context}
    if args.fit:
        overrides = {"teacher": teacher}
        if args.student_model:
            overrides["student"] = {"model": args.student_model}
        cfg = load_config(args.config, overrides)
    else:
        cfg = load_teacher_config(args.config, teacher)
    if args.visualize:
        cfg.visualization.enabled = True
    if args.end_effector:
        cfg.end_effector.preprocessing = args.end_effector
    if args.end_effector_mask and not cfg.end_effector.enabled:
        parser.error("Select --end-effector grid or dilate to use --end-effector-mask")
    if args.output and cfg.end_effector.enabled and args.end_effector_mask is None:
        if args.root.resolve() != DATA.resolve():
            parser.error("Set --end-effector-mask for your dataset")
        args.end_effector_mask = MASKS / f"episode{args.episode}.npz"
    return args, cfg


def preview(args, cfg):
    context = cfg.teacher.context
    if args.hdf5:
        fps = 30.0 if args.fps is None else args.fps
        ids = sample_hdf5(args.hdf5, context, fps)
        print(json.dumps({"context_frames": ids}))
    else:
        fps, ids = prepare_context(args.root, args.episode, context, args.fps)
        save_selection(args.episode, context, fps, ids)


def save_selection(episode, context, fps, ids, output=None):
    record = {
        "episode": episode,
        "method": context.sampling,
        "fps": fps,
        "requested": context.num_frames,
        "frames": ids,
        "context": context.model_dump(),
    }
    print(json.dumps(record))
    if output is not None:
        (output / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
