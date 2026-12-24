"""A single-frame student. No video, timestamps, wrist images, or future frames."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18
from torchvision.transforms.functional import gaussian_blur

from ..end_effector import visible_cells
from ..video import sha256

CACHE = Path("cache/student")


def build(settings, grid, *, pretrained):
    """Only a new training run needs a standalone ImageNet backbone."""
    weights = None
    if pretrained:
        weights = settings.evp.backbone or CACHE / "resnet18-f37072fd.pth"
        if not weights.is_file():
            raise FileNotFoundError(f"Set student.evp.backbone to ResNet18 weights: {weights}")
        if weights.name == "resnet18-f37072fd.pth" and sha256(weights) != (
            "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
        ):
            raise ValueError(f"Invalid ImageNet ResNet18 checksum: {weights}")
    return EVP(
        grid=grid, backbone=weights, sigma=settings.sigma, preprocessing=settings.preprocessing
    )


@torch.no_grad()
def encode_prompts(prompts, settings):
    """Encode once per unique instruction, outside the policy control loop."""
    clip_dir = settings.evp.clip_dir or CACHE / "clip-vit-base-patch32"
    if not clip_dir.is_dir():
        raise FileNotFoundError(
            f"Uncached instruction. Set student.evp.clip_dir to CLIP ViT-B/32: {clip_dir}"
        )
    from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

    texts = sorted(set(prompts))
    tokenizer = CLIPTokenizerFast.from_pretrained(clip_dir, local_files_only=True)
    model = CLIPTextModelWithProjection.from_pretrained(
        clip_dir, local_files_only=True, use_safetensors=True
    ).eval()
    result = {}
    for text in texts:
        tokens = tokenizer(text, return_tensors="pt")
        if tokens.input_ids.shape[1] > model.config.max_position_embeddings:
            raise ValueError("Instruction exceeds CLIP context length")
        vector = model(**tokens).text_embeds[0]
        if vector.shape != (512,) or not torch.isfinite(vector).all():
            raise ValueError("Expected a finite 512-D CLIP text projection")
        result[text] = F.normalize(vector, dim=0)
    return result


class MaskHead(nn.Module):
    """Fuse local RGB features with instruction-conditioned scale and bias."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(448, 64, 1), nn.GroupNorm(8, 64))
        self.condition = nn.Linear(512, 128)
        self.readout = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, features, text):
        scale, bias = self.condition(text).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        x = self.project(features) * (1 + scale) + bias
        return self.readout(x).squeeze(1).sigmoid()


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


class EVP(nn.Module):
    def __init__(self, grid, backbone=None, sigma=4.0, *, preprocessing="dilate"):
        super().__init__()
        if preprocessing not in ("dilate", "soft", "grid", "none"):
            raise ValueError(f"Unknown EVP preprocessing mode: {preprocessing!r}")
        self.preprocessing = preprocessing
        self.grid = tuple(grid)
        self.sigma = sigma
        net = resnet18(weights=None)
        if backbone is not None:
            net.load_state_dict(torch.load(backbone, map_location="cpu", weights_only=True))
        self.stages = (
            nn.ModuleList(
                [
                    nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),
                    net.layer2,
                    net.layer3,
                ]
            )
            .requires_grad_(False)
            .eval()
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.head = MaskHead()

    def train(self, mode=True):
        super().train(mode)
        self.stages.eval()  # Never update pretrained BatchNorm statistics.
        return self

    def features(self, rgb):
        size = tuple(32 * n for n in self.grid)
        x = F.interpolate(rgb, size, mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        maps = []
        for stage in self.stages:
            x = stage(x)
            maps.append(F.adaptive_avg_pool2d(x, self.grid))
        return torch.cat(maps, dim=1)

    def forward(self, rgb, text, *, end_effector_cells=None, end_effector_preprocessing="inherit"):
        return preprocess(
            rgb,
            self.head(self.features(rgb), text),
            preprocessing=self.preprocessing,
            sigma=self.sigma,
            end_effector_cells=end_effector_cells,
            end_effector_preprocessing=end_effector_preprocessing,
        )
