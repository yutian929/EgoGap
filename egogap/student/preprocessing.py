"""Render single-frame Student predictions independently of the scoring backend."""

import torch
import torch.nn.functional as F

from ..end_effector import visible_cells


def _check_shapes(rgb, mask):
    if mask.ndim != 3 or rgb.ndim != 4 or mask.shape[0] != rgb.shape[0] or rgb.shape[1] != 3:
        raise ValueError("Expected RGB [B,3,H,W] and a mask [B,rows,cols]")


def _pixels(cells, rgb):
    return F.interpolate(cells[:, None].float(), size=rgb.shape[-2:], mode="nearest")


def dilated_black(rgb, mask):
    """Keep cells scoring at least 0.5 and their eight neighbors, black out the rest."""
    return preprocess(rgb, mask)[0]


def blend(rgb, mask, sigma=4.0, *, keep=None):
    """BCHW RGB in [0,1] and BHW cell scores. Preserve the input resolution."""
    from torchvision.transforms.functional import gaussian_blur

    _check_shapes(rgb, mask)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    height, width = rgb.shape[-2:]
    scale = min(1.0, 256 / max(height, width))
    size = (round(height * scale), round(width * scale))
    radius = min(int(3 * sigma + 0.5), min(size) - 1)
    if radius < 1:
        raise ValueError("Image or blur radius is too small")
    small = F.interpolate(rgb, size, mode="bilinear", align_corners=False, antialias=True)
    blurred = gaussian_blur(small, 2 * radius + 1, sigma=sigma)
    background = F.interpolate(blurred, (height, width), mode="bilinear", align_corners=False)
    alpha = F.interpolate(mask[:, None], (height, width), mode="bilinear", align_corners=False)
    if keep is not None:
        alpha = alpha.masked_fill(_pixels(keep, rgb).bool(), 1.0)
    return torch.lerp(background, rgb, alpha).clamp(0, 1)


def preprocess(
    rgb,
    scores,
    *,
    preprocessing="dilate",
    sigma=4.0,
    end_effector_cells=None,
    end_effector_preprocessing="inherit",
):
    """Render raw task scores and return the merged, undilated relevance grid."""
    _check_shapes(rgb, scores)
    labels = scores
    extra = None
    if end_effector_cells is not None and end_effector_preprocessing != "none":
        if end_effector_cells.shape != scores.shape or end_effector_cells.dtype != torch.bool:
            raise ValueError("Expected boolean end_effector_cells matching the score grid")
        labels = scores.masked_fill(end_effector_cells, 1.0)
        if end_effector_preprocessing in ("inherit", preprocessing):
            scores = labels
        else:
            # A grid-only projection must never enter the task's dilation.
            extra = visible_cells(end_effector_cells, end_effector_preprocessing)
    if preprocessing == "none":
        return rgb, labels
    if preprocessing == "soft":
        return blend(rgb, scores, sigma, keep=extra), labels
    keep = visible_cells(scores >= 0.5, preprocessing)
    if extra is not None:
        keep |= extra
    return rgb * _pixels(keep, rgb).to(rgb.dtype), labels
