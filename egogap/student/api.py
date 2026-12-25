"""Public training and inference API. No experiment directory or Teacher process required."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from PIL import Image

from ..config import load_student_config
from ..end_effector import end_effector_cells, torch_mask
from .data import episodes
from .registry import MODELS, batch_features, checkpoint_module

if TYPE_CHECKING:
    import torch


class Prediction(NamedTuple):
    """Processed RGB at input resolution and per-cell scores in [0, 1]."""

    rgb: np.ndarray | torch.Tensor
    relevance: np.ndarray | torch.Tensor


class Student:
    """Fit from completed Teacher results or load a trained model for inference."""

    def __init__(self, model=None, *, config=None, device=None, checkpoint=None):
        overrides = {"model": model, "device": device, "checkpoint": checkpoint}
        options = {k: v for k, v in overrides.items() if v is not None}
        cfg = load_student_config(config, options)
        self._cfg = cfg.student
        self._end_effector = cfg.end_effector
        settings = self._cfg
        try:
            import torch

            self._backend = MODELS[settings.model]()
        except ImportError as exc:
            raise ImportError("Install 'egogap[student]' to use Student") from exc
        if settings.device == "auto":
            settings.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(settings.device)
        self._net = None
        self._prompts = {}
        self.grid = None
        self.metrics = None
        if settings.checkpoint is not None:
            self._load(settings.checkpoint)

    @property
    def config(self):
        """Student settings with the selected device and checkpoint options."""
        return self._cfg.model_copy(deep=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release network and cached instruction tensors."""
        self._net = None
        self._prompts.clear()
        self.grid = None

    def _build(self, grid, weights=None):
        import torch

        # Network construction only uses CPU randomness. Preserve the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self._cfg.train.seed)
            net = self._backend.build(self._cfg, grid, pretrained=weights is None)
        if weights is not None:
            checkpoint_module(net).load_state_dict(weights, strict=True)
        return net.to(self._device)

    def _load(self, path):
        import torch

        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved.get("format_version", 1) != 1:
            raise ValueError("Unsupported Student checkpoint version")
        settings = self._cfg
        # Both historical RoboTwin formats are unversioned EVP checkpoints.
        model = saved.get("model", "evp")
        if model != settings.model:
            raise ValueError(
                f"Checkpoint model {model!r} differs from student.model={settings.model!r}"
            )
        grid = tuple(saved["grid"])
        if len(grid) != 2 or any(type(n) is not int or n < 2 for n in grid):
            raise ValueError("Invalid checkpoint grid. Expected (rows, cols)")
        settings.sigma = saved.get("sigma", settings.sigma)
        prompts = saved.get("prompts")
        if prompts is None:
            prompts = {saved["instruction"]: saved["text"]}
        self._prompts = {k: None if v is None else v.to(self._device) for k, v in prompts.items()}
        self._net = self._build(grid, saved["weights"]).eval().requires_grad_(False)
        self.grid = grid
        self.metrics = saved.get("metrics")

    def _encode(self, instructions):
        missing = set(instructions) - self._prompts.keys()
        if not hasattr(self._backend, "encode_prompts"):
            # A multimodal encoder reads the instruction alongside each frame.
            self._prompts.update(dict.fromkeys(missing))
        elif missing:
            vectors = self._backend.encode_prompts(missing, self._cfg)
            self._prompts.update({k: v.to(self._device) for k, v in vectors.items()})

    def fit(self, results, *, validation=None, output=None):
        """Train from a Result, run directory, or iterable of either.

        A loaded checkpoint supplies initial weights. Every fit starts a fresh optimizer.
        Pass a new .pt path to save the selected model with its prompts and metrics.
        """
        from .training import fit

        if output is not None and Path(output).expanduser().exists():
            raise FileExistsError(output)
        train = episodes(results)
        dev = [] if validation is None else episodes(validation)
        if {e.result.path for e in train} & {e.result.path for e in dev}:
            raise ValueError("Use separate Teacher runs for training and validation")
        grid = train[0].grid
        if any(e.grid != grid for e in train + dev) or self.grid not in (None, grid):
            raise ValueError("Teacher results and Student checkpoint must share one grid")
        weights = None if self._net is None else checkpoint_module(self._net).state_dict()
        net = self._build(grid, weights)
        self._encode(e.instruction for e in train + dev)
        metrics = fit(net, train, dev, self._prompts, self._device, self._cfg.train)
        self._net = net.eval().requires_grad_(False)
        self.grid = grid
        self.metrics = metrics
        if output is not None:
            self.save(output)
        return metrics

    def save(self, path):
        """Save Student weights and metadata without replacing an existing checkpoint."""
        import torch

        if self._net is None:
            raise RuntimeError("Fit a Student or supply checkpoint= before saving")
        path = Path(path).expanduser().absolute()
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = self._cfg
        record = {
            "format_version": 1,
            "model": settings.model,
            "grid": self.grid,
            "sigma": settings.sigma,
            "weights": {k: v.cpu() for k, v in checkpoint_module(self._net).state_dict().items()},
            "prompts": {k: None if v is None else v.cpu() for k, v in self._prompts.items()},
            "train": settings.train.model_dump(mode="json"),
            "metrics": self.metrics,
        }
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "checkpoint.pt"
            torch.save(record, staged)
            path.hardlink_to(staged)
        return path

    def predict(self, rgb, instruction=None, *, batch_size=24, end_effector_mask=None):
        """Predict independent frames, preserving the input's batch dimension.

        Accept uint8 NumPy HWC/BHWC, a PIL image or float Torch CHW/BCHW in [0,1].
        Torch outputs stay on the Student device. A single cached instruction is optional.
        For end-effector preprocessing, pass a boolean [H,W] or [B,H,W] pixel mask.
        Only projected cells score 1 in the returned grid. Expansion affects RGB only.
        """
        import torch

        if self._net is None:
            raise RuntimeError("Fit a Student or supply checkpoint= before prediction")
        if instruction is None and len(self._prompts) == 1:
            instruction = next(iter(self._prompts))
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Provide one nonempty instruction for this batch")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be positive")
        if isinstance(rgb, Image.Image):
            rgb = np.array(rgb.convert("RGB"))
        numpy_input = isinstance(rgb, np.ndarray)
        if numpy_input:
            if rgb.dtype != np.uint8 or rgb.ndim not in (3, 4) or rgb.shape[-1] != 3:
                raise ValueError("Expected uint8 RGB [H,W,3] or [B,H,W,3]")
            x = torch.from_numpy(np.require(rgb, requirements=["C", "W"])).movedim(-1, -3)
        elif isinstance(rgb, torch.Tensor):
            if rgb.ndim not in (3, 4) or rgb.shape[-3] != 3 or not rgb.is_floating_point():
                raise ValueError("Expected float RGB [3,H,W] or [B,3,H,W]")
            if not ((rgb >= 0) & (rgb <= 1)).all():
                raise ValueError("Expected finite RGB in [0,1]")
            x = rgb
        else:
            raise TypeError("Expected an RGB NumPy array, PIL image or Torch tensor")
        single = x.ndim == 3
        if single:
            x = x.unsqueeze(0)
        if not len(x) or min(x.shape[-2:]) < 2:
            raise ValueError("Provide at least one RGB image with both dimensions >= 2")
        if self._end_effector.enabled:
            from .preprocessing import preprocess

            shape = x.shape[-2:] if single else (len(x), *x.shape[-2:])
            keep = torch_mask(end_effector_mask, shape).reshape(len(x), *x.shape[-2:])
        instruction = instruction.strip()
        self._encode([instruction])
        vector = self._prompts[instruction]
        images, scores = [], []
        with torch.no_grad():
            for i, batch in enumerate(x.split(batch_size)):
                batch = batch.to(self._device, dtype=torch.float32)
                if numpy_input:
                    batch = batch / 255
                if self._end_effector.enabled:
                    start = i * batch_size
                    cells = end_effector_cells(
                        keep[start : start + len(batch)].to(self._device),
                        self.grid,
                        margin_px=self._end_effector.margin_px,
                    )
                    # The same features/head contract is used for fitting. Projection
                    # and rendering do not require backend-specific forward kwargs.
                    features, text = batch_features(self._net, batch, instruction, vector)
                    raw_scores = self._net.head(features, text)
                    image, mask = preprocess(
                        batch,
                        raw_scores,
                        preprocessing=self._cfg.preprocessing,
                        sigma=self._cfg.sigma,
                        end_effector_cells=cells,
                        end_effector_preprocessing=self._end_effector.preprocessing,
                    )
                else:
                    text = instruction if vector is None else vector.expand(len(batch), -1)
                    image, mask = self._net(batch, text)
                if numpy_input:
                    image = image.movedim(1, -1).mul(255).round().byte().cpu()
                    mask = mask.cpu()
                images.append(image)
                scores.append(mask)
        image, mask = torch.cat(images), torch.cat(scores)
        if single:
            image, mask = image[0], mask[0]
        if numpy_input:
            return Prediction(image.contiguous().numpy(), mask.numpy())
        return Prediction(image, mask)
