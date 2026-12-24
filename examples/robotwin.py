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


if __name__ == "__main__":
    cfg = egogap.load_config(CONFIG)
    inputs = episode_inputs(cfg.teacher.context, episode=0)
    if cfg.end_effector.enabled:
        from .robotwin_end_effector import MASKS, load_mask

        inputs["end_effector_mask"] = load_mask(MASKS / "episode0.npz")
    with egogap.EgoGap(config=cfg, gpu=0) as teacher:
        result = teacher.annotate(
            **inputs,
            target_frames=[0, 61, 153],  # Omit to label the entire episode.
            output=ROOT / "outputs/preview/episode0_head_camera",
        )
    print(result.relevance.shape)
    if cfg.end_effector.enabled:
        np.save(result.path / "processed_rgb.npy", result.render_rgb())
    print(result.visualize())
