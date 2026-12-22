"""Read a RoboTwin demonstration with h5py and call the generic EgoGap RGB API."""

import io
import json
from pathlib import Path

import av
import h5py
import numpy as np
from PIL import Image

import egogap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/robotwin/place_container_plate/aloha-agilex_clean_50"
CONFIG = Path(__file__).with_suffix(".yaml")


def decode_rgb(encoded):
    if isinstance(encoded, np.ndarray) and encoded.ndim == 3:
        return encoded
    with Image.open(io.BytesIO(bytes(encoded))) as image:
        # Legacy RoboTwin JPEGs have reversed channels. XPL-RGB1 marks standard RGB.
        rgb = np.asarray(image.convert("RGB"))
        return rgb if image.info.get("comment") == b"XPL-RGB1" else rgb[:, :, ::-1]


def read_episode(root=DATA, episode=0, camera="head_camera", index=7, fps=None):
    """Read the RGB array, seen instruction and playback rate of one demonstration."""
    root = Path(root)
    name = f"episode{episode}"
    with h5py.File(root / "data" / f"{name}.hdf5", "r") as file:
        frames = np.stack([decode_rgb(buf) for buf in file[f"observation/{camera}/rgb"][:]])
    instructions = json.loads((root / "instructions" / f"{name}.json").read_text())
    instruction = instructions["seen"][index]
    if fps is None:
        with av.open(str(root / "video" / f"{name}.mp4")) as video:
            fps = float(video.streams.video[0].average_rate)
    return frames, instruction, fps


if __name__ == "__main__":
    frames, instruction, fps = read_episode(episode=0)
    with egogap.EgoGap(config=CONFIG, gpu=0) as teacher:
        result = teacher.annotate(
            frames,
            instruction,
            fps=fps,
            target_frames=[0, 61, 153],  # Omit to label the entire episode.
            output=ROOT / "outputs/preview/episode0_head_camera",
        )
    print(result.relevance.shape)
    print(result.path / "visualization/report.html")
