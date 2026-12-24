"""Read RoboTwin episodes and preview context selection without decoding the images."""

import io
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

import egogap

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/robotwin/place_container_plate/aloha-agilex_clean_50"
CONFIG = ROOT / "examples/robotwin.yaml"


def decode_rgb(encoded):
    if isinstance(encoded, np.ndarray) and encoded.ndim == 3:
        return encoded
    with Image.open(io.BytesIO(bytes(encoded))) as image:
        # Legacy RoboTwin JPEGs have reversed channels. XPL-RGB1 marks standard RGB.
        rgb = np.asarray(image.convert("RGB"))
        return rgb if image.info.get("comment") == b"XPL-RGB1" else rgb[:, :, ::-1]


def episode_fps(root, episode):
    with av.open(str(Path(root) / "video" / f"episode{episode}.mp4")) as video:
        return float(video.streams.video[0].average_rate)


def read_arms(file):
    """RoboTwin state is already sampled at the RGB frame indices."""
    try:
        return {
            side: (file[f"endpose/{side}_endpose"][:], file[f"endpose/{side}_gripper"][:])
            for side in ("left", "right")
        }
    except KeyError as exc:
        raise ValueError(
            "three_signal requires RoboTwin endpose/{left,right}_{endpose,gripper}. "
            "Use uniform for demonstrations without trajectories."
        ) from exc


def episode_inputs(context, root=DATA, episode=0, camera="head_camera", index=7, fps=None):
    """Build annotate kwargs. Open the episode once and read arm state only if needed."""
    import h5py

    root = Path(root)
    name = f"episode{episode}"
    inputs = {}
    with h5py.File(root / "data" / f"{name}.hdf5", "r") as file:
        if context is not None and context.sampling == "three_signal":
            inputs["trajectory"] = read_arms(file)
        inputs["frames"] = np.stack(
            [decode_rgb(buf) for buf in file[f"observation/{camera}/rgb"][:]]
        )
    instructions = json.loads((root / "instructions" / f"{name}.json").read_text())
    inputs["instruction"] = instructions["seen"][index]
    inputs["fps"] = fps if fps is not None else episode_fps(root, episode)
    return inputs


def read_episode(root=DATA, episode=0, camera="head_camera", index=7, fps=None):
    """Retain the original RGB, text and fps return values for video-only callers."""
    inputs = episode_inputs(None, root, episode, camera, index, fps)
    return inputs["frames"], inputs["instruction"], inputs["fps"]


def sample_hdf5(path, context, fps):
    """Support standalone trajectory files as well as full head-camera episodes."""
    import h5py

    with h5py.File(path, "r") as file:
        arms = read_arms(file) if context.sampling == "three_signal" else None
        if "observation/head_camera/rgb" in file:
            count = len(file["observation/head_camera/rgb"])
        elif arms is not None:
            count = len(arms["left"][0])
        else:
            raise ValueError("Uniform sampling requires observation/head_camera/rgb")
    return egogap.sample_context(context, count, fps=fps, trajectory=arms)


def prepare_context(root, episode, context, fps=None):
    """Preview the same source frame indices Teacher.annotate will use."""
    fps = episode_fps(root, episode) if fps is None else fps
    path = Path(root) / "data" / f"episode{episode}.hdf5"
    return fps, sample_hdf5(path, context, fps)
