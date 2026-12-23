"""Print the context_frames argument for EgoGap.annotate() as JSON."""

import argparse
import json

import h5py

from egogap.sampling import MotionSettings, select_frames

from .robotwin import read_arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", help="RoboTwin HDF5 episode")
    parser.add_argument("-n", "--num-frames", type=int, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    with h5py.File(args.episode, "r") as file:
        inputs = read_arms(file)
    ids = select_frames(inputs, args.num_frames, settings=MotionSettings(fps=args.fps))
    print(json.dumps({"context_frames": ids}))


if __name__ == "__main__":
    main()
