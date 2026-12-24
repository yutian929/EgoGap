"""Head-camera masks for ALOHA-AgileX. No SAPIEN or GPU import needed."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MASKS = ROOT / "outputs/end_effector_projection/clean50"
TEACHER = ROOT / "outputs/robotwin/place_container_plate/aloha-agilex_clean_50"
LINKS = tuple(f"{prefix}_link{i}" for prefix in ("fl", "fr") for i in (6, 7, 8))


def end_effector_ids(robot, link_names=LINKS):
    """Resolve end-effector links after reset. ALOHA shares an articulation across arms."""
    links = {link.name: int(link.entity.per_scene_id) for link in robot.left_entity.get_links()}
    missing = set(link_names) - links.keys()
    if missing:
        raise ValueError(f"Missing end-effector links: {sorted(missing)}")
    return tuple(links[name] for name in link_names)


def visible_mask(actors, ids):
    """Use raw head Segmentation[..., 1] from the RGB exposure, before any scene update."""
    actors = np.asarray(actors)
    if actors.ndim != 2 or actors.dtype.kind not in "ui":
        raise ValueError("Expected the [H,W] integer actor channel")
    if not len(ids) or len(set(ids)) != len(ids) or min(ids) <= 0:
        raise ValueError("Expected distinct positive scene IDs")
    return np.isin(actors, ids)


def mask_path(source):
    """Infer only the matching clean50 head-camera path, never a wrist or custom dataset."""
    path = Path(source).resolve()
    if path.parent.name == "head_camera" and path.name == "input.npy":
        episode = path.parent.parent
        if (
            episode.parent == TEACHER.resolve()
            and episode.name.startswith("episode")
            and episode.name.removeprefix("episode").isdigit()
        ):
            return MASKS / f"{episode.name}.npz"
    return None


def load_mask(path):
    """Read a boolean .npy or a clean50 .npz ordered by original HDF5 frame."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No end-effector mask at {path}. For clean50, run examples.robotwin_project."
        )
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(path, allow_pickle=False) as data:
        masks = data["envelope"]
        if (
            masks.dtype != np.bool_
            or masks.ndim != 4
            or masks.shape[1] != 2
            or not np.array_equal(data["t"], np.arange(len(masks)))
        ):
            raise ValueError("Expected dense boolean clean50 envelope [T,2,H,W] in frame order")
        return masks.any(axis=1)
