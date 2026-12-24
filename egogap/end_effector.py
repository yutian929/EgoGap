"""Project a visible end-effector silhouette onto the existing relevance grid."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def load_mask(path, *, parts=None):
    """Read a boolean NPY or combine time-aligned parts from an envelope archive."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(path, allow_pickle=False) as data:
        masks = data["envelope"]
        if (
            masks.dtype != np.bool_
            or masks.ndim != 4
            or masks.shape[1] < 1
            or (parts is not None and masks.shape[1] != parts)
            or not np.array_equal(data["t"], np.arange(len(masks)))
        ):
            raise ValueError("Expected dense boolean envelope [T,parts,H,W] in frame order")
        return masks.any(axis=1)


def check_mask(mask, shape):
    """An empty mask is valid when no end effector is visible. Never broadcast frames."""
    if mask is None:
        raise ValueError(
            "End-effector preprocessing requires a synchronized boolean end_effector_mask"
        )
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != tuple(shape):
        raise ValueError(f"Expected boolean end_effector_mask with shape {tuple(shape)}")
    return mask


def torch_mask(mask, shape):
    import torch

    if isinstance(mask, torch.Tensor):
        if mask.dtype != torch.bool or mask.shape != tuple(shape):
            raise ValueError(f"Expected boolean end_effector_mask with shape {tuple(shape)}")
        return mask
    return torch.from_numpy(np.require(check_mask(mask, shape), requirements=["C", "W"]))


def _expand(mask, radius):
    if not radius:
        return mask
    if isinstance(mask, np.ndarray):
        expand = ImageFilter.MaxFilter(2 * radius + 1)
        frames = mask.reshape(-1, *mask.shape[-2:])
        return np.stack([np.asarray(Image.fromarray(m).filter(expand)) for m in frames]).reshape(
            mask.shape
        )

    import torch.nn.functional as F

    frames = mask.reshape(-1, 1, *mask.shape[-2:]).float()
    return F.max_pool2d(frames, 2 * radius + 1, 1, radius).bool().reshape(mask.shape)


def end_effector_cells(mask, grid, *, margin_px=0):
    """Map boolean [H,W] or [B,H,W] to [rows,cols] or [B,rows,cols] by any overlap."""
    rows, cols = grid
    if getattr(mask, "ndim", 0) not in (2, 3) or min(*mask.shape, rows, cols) <= 0:
        raise ValueError("Expected a nonempty end_effector_mask and positive grid dimensions")
    if not isinstance(margin_px, int) or margin_px < 0:
        raise ValueError("margin_px must be a nonnegative integer")
    numpy_input = isinstance(mask, np.ndarray)
    if numpy_input:
        check_mask(mask, mask.shape)
    else:
        mask = torch_mask(mask, mask.shape)
    height, width = mask.shape[-2:]
    mask = _expand(mask, margin_px)
    if height % rows == 0 and width % cols == 0:
        blocks = mask.reshape(*mask.shape[:-2], rows, height // rows, cols, width // cols)
        return blocks.any((-3, -1))

    # Student inputs need not divide evenly. Match nearest-neighbor upsampling
    # exactly so a boundary pixel belongs to only one cell.
    shape = (*mask.shape[:-2], rows, cols)
    if numpy_input:
        cells = np.zeros(shape, dtype=bool)
        *batch, y, x = mask.nonzero()
    else:
        cells = mask.new_zeros(shape)
        *batch, y, x = mask.nonzero(as_tuple=True)
    cells[(*batch, y * rows // height, x * cols // width)] = True
    return cells


def apply_end_effector(scores, end_effector_mask, settings):
    """Set projected cells to 1 before preprocessing. Leave the raw scores intact."""
    if not settings.enabled:
        return scores
    if (
        scores.ndim not in (2, 3)
        or getattr(end_effector_mask, "ndim", 0) != scores.ndim
        or end_effector_mask.shape[:-2] != scores.shape[:-2]
    ):
        raise ValueError("Expected one boolean end_effector_mask per relevance grid")
    if not isinstance(scores, np.ndarray):
        end_effector_mask = torch_mask(end_effector_mask, end_effector_mask.shape).to(scores.device)
    else:
        check_mask(end_effector_mask, end_effector_mask.shape)
    cells = end_effector_cells(end_effector_mask, scores.shape[-2:], margin_px=settings.margin_px)
    if isinstance(scores, np.ndarray):
        return np.where(cells, 1.0, scores)
    return scores.masked_fill(cells, 1.0)


def visible_cells(cells, preprocessing):
    """Expand a boolean grid for display only. Never change the training labels."""
    if preprocessing == "grid":
        return cells
    if preprocessing != "dilate":
        raise ValueError(f"Unknown grid preprocessing mode: {preprocessing!r}")
    if isinstance(cells, np.ndarray):
        padding = [(0, 0)] * (cells.ndim - 2) + [(1, 1), (1, 1)]
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(cells, padding), (3, 3), axis=(-2, -1)
        )
        return windows.any(axis=(-2, -1))

    import torch.nn.functional as F

    return F.max_pool2d(cells.unsqueeze(-3).float(), 3, 1, 1).squeeze(-3).bool()


def render_teacher(rgb, scores, *, end_effector_cells=None, end_effector_preprocessing="dilate"):
    """Render raw task scores and the projected cells with independent expansion."""
    rows, cols = scores.shape
    height, width = rgb.shape[:2]
    if height % rows or width % cols:
        raise ValueError("Teacher grid must divide the RGB resolution")
    cells = np.isfinite(scores) & (scores >= 0.5)
    if end_effector_cells is not None and end_effector_preprocessing in ("inherit", "dilate"):
        cells |= end_effector_cells
    keep = visible_cells(cells, "dilate")
    if end_effector_cells is not None and end_effector_preprocessing == "grid":
        keep |= end_effector_cells
    return rgb * keep.repeat(height // rows, 0).repeat(width // cols, 1)[..., None]
