"""Run from the EgoGap repository with python -m examples.robotwin_sampling.

Print the chosen indices by default. Supplying --output also runs the VLM.
YAML controls the method and budget unless explicitly overridden on the CLI.
"""

import argparse
import json
from pathlib import Path

import h5py

import egogap

from .robotwin import CONFIG, DATA, episode_fps, episode_inputs, read_arms
from .robotwin_end_effector import MASKS, load_mask


def sampling_config(config, n=None, method=None):
    overrides = {}
    if n is not None:
        overrides["num_frames"] = n
    if method is not None:
        overrides["sampling"] = method
    return egogap.load_config(config, {"teacher": {"context": overrides}})


def prepare_context(root, episode, n=None, method=None, *, config=CONFIG):
    """Preview through the same sampler as annotate, without decoding RGB or loading a model."""
    cfg = sampling_config(config, n, method)
    fps = episode_fps(root, episode)
    with h5py.File(Path(root) / "data" / f"episode{episode}.hdf5", "r") as file:
        count = len(file["observation/head_camera/rgb"])
        arms = read_arms(file) if cfg.teacher.context.sampling == "three_signal" else None
    ids = egogap.sample_context(cfg.teacher.context, count, fps=fps, trajectory=arms)
    return fps, ids, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--index", type=int, default=7, help="Seen instruction index")
    parser.add_argument("-n", "--num-frames", type=int)
    parser.add_argument("--sampling", choices=("three_signal", "uniform"))
    parser.add_argument("--gpu")
    parser.add_argument(
        "--end-effector-mask", type=Path, help="Boolean [T,H,W] .npy or clean50 .npz"
    )
    parser.add_argument("--targets", nargs="+", type=int, help="Query frames, default all")
    parser.add_argument("--output", type=Path, help="New output directory for annotation")
    args = parser.parse_args()
    if args.output is None:
        fps, ids, cfg = prepare_context(
            args.root, args.episode, args.num_frames, args.sampling, config=args.config
        )
    else:
        cfg = sampling_config(args.config, args.num_frames, args.sampling)
        inputs = episode_inputs(cfg.teacher.context, args.root, args.episode, index=args.index)
        if cfg.end_effector.enabled:
            if args.end_effector_mask is None and args.root.resolve() != DATA.resolve():
                parser.error("Set --end-effector-mask for your dataset")
            inputs["end_effector_mask"] = load_mask(
                args.end_effector_mask or MASKS / f"episode{args.episode}.npz"
            )
        with egogap.EgoGap(config=cfg, gpu=args.gpu) as teacher:
            result = teacher.annotate(**inputs, target_frames=args.targets, output=args.output)
        fps, ids = inputs["fps"], result.context_indices
    record = {
        "episode": args.episode,
        "method": cfg.teacher.context.sampling,
        "fps": fps,
        "requested": cfg.teacher.context.num_frames,
        "frames": ids,
        "context": cfg.teacher.context.model_dump(),
    }
    print(json.dumps(record))
    if args.output is not None:
        (result.path / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
        if cfg.end_effector.enabled:
            import numpy as np

            np.save(result.path / "processed_rgb.npy", result.render_rgb())


if __name__ == "__main__":
    main()
