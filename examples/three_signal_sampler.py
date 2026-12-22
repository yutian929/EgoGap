"""Compatibility entry point for the earlier HDF5 preview script.

New code should use context.sampling="three_signal" and annotate(trajectory=...).
"""

import json

from egogap.sampling import (
    ModalCost,
    MotionSettings,
    importance,
    motion_signals,
    pelt,
    select_frames,
    select_weighted,
)

if __package__:
    from .robotwin import read_arms
else:
    from robotwin import read_arms

__all__ = [
    "ModalCost",
    "MotionSettings",
    "context_override",
    "importance",
    "motion_signals",
    "pelt",
    "read_arms",
    "select_frames",
    "select_weighted",
]


def context_override(arms, n, *, settings=None):
    """Pass this dictionary as overrides to egogap.load_config."""
    ids = select_frames(arms, n, settings=settings or MotionSettings())
    return {"context": {"sampling": "manual", "num_frames": len(ids), "frame_indices": ids}}


if __name__ == "__main__":
    import argparse

    import h5py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", help="RoboTwin HDF5 episode")
    parser.add_argument("-n", "--num-frames", "--budget", type=int, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    with h5py.File(args.episode, "r") as file:
        inputs = read_arms(file)
    print(
        json.dumps(context_override(inputs, args.num_frames, settings=MotionSettings(fps=args.fps)))
    )
