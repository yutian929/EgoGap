"""Validated defaults, user overrides, and effective run settings."""

import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

PACKAGE = Path(__file__).resolve().parent
MODEL_NAMES = {
    "qwen8b": "Qwen3-VL-8B-Instruct",
    "qwen32b": "Qwen3-VL-32B-Instruct",
    "rynn9b": "RynnBrain1.1-9B",
}
Unit = Annotated[float, Field(ge=0, le=1)]
Pixel = Annotated[int, Field(ge=0, le=255)]
MemoryFraction = Annotated[float, Field(gt=0, le=1)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Context(Settings):
    sampling: Literal["uniform", "three_signal", "manual"]
    num_frames: PositiveInt
    max_long_side: PositiveInt
    frame_indices: list[NonNegativeInt] | None

    @model_validator(mode="after")
    def sampling_options(self):
        if self.sampling == "three_signal":
            if self.num_frames < 2:
                raise ValueError(
                    "three_signal requires teacher.context.num_frames >= 2 for the endpoints"
                )
            if self.frame_indices is not None:
                raise ValueError(
                    "Set teacher.context.frame_indices to null for three_signal sampling"
                )
        return self


class Annotation(Settings):
    stride: PositiveInt
    frames: list[NonNegativeInt] | None
    start_frame: NonNegativeInt
    end_frame: PositiveInt | None


# Use the same RGB triplet to draw the box and name it in the model prompt.
BOX_COLORS = {
    "green": (0, 255, 0),
    "red": (255, 0, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
    "orange": (255, 165, 0),
    "purple": (128, 0, 128),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}


class Box(Settings):
    color: tuple[Pixel, Pixel, Pixel]
    width: PositiveInt

    @field_validator("color", mode="before")
    @classmethod
    def parse_color(cls, value):
        if not isinstance(value, str):
            return value
        name = value.strip().lower()
        if name in BOX_COLORS:
            return BOX_COLORS[name]
        if re.fullmatch(r"#[0-9a-f]{6}", name):
            return tuple(bytes.fromhex(name[1:]))
        raise ValueError("Use a box color name, [R, G, B], or a quoted #RRGGBB value")

    @property
    def color_description(self) -> str:
        for name, rgb in BOX_COLORS.items():
            if self.color == rgb:
                return name
        return f"RGB{self.color}"


class GridSettings(Settings):
    cols: Annotated[int, Field(ge=2)]
    rows: Annotated[int, Field(ge=2)]
    min_cell_px: PositiveInt
    max_long_side: Annotated[int, Field(ge=224)]
    box: Box


class Inference(Settings):
    batch_size: PositiveInt
    temperature: Literal[0.0]
    max_tokens: Literal[1]
    logprobs: Annotated[int, Field(ge=5, le=20)]
    warmup: bool


class Scoring(Settings):
    levels: list[str]
    weights: list[Unit]
    min_probability_mass: Unit
    max_retries: NonNegativeInt

    @field_validator("levels", mode="before")
    @classmethod
    def validate_levels(cls, value):
        if not isinstance(value, list) or len(value) < 2:
            raise ValueError("Provide at least two distinct scoring levels")
        items = ["Yes" if x is True else "No" if x is False else str(x).strip() for x in value]
        if any(not x for x in items) or len(set(items)) != len(items):
            raise ValueError("Scoring levels must be non-empty and distinct")
        return items

    @field_validator("weights")
    @classmethod
    def validate_weights(cls, value, info):
        levels = info.data.get("levels")
        if levels is not None and len(value) != len(levels):
            raise ValueError("Number of weights must match number of scoring levels")
        if len(value) < 2 or sorted(value) != value or value[0] == value[-1]:
            raise ValueError("Provide non-decreasing weights spanning at least two values")
        return value


class Visualization(Settings):
    enabled: bool
    colormap: str
    overlay_alpha: Unit
    save_frame_preview: bool
    save_query_examples: bool
    save_all_queries: bool
    export_video: bool
    export_html: bool


class Output(Settings):
    root: Path
    save_rgb: bool
    save_probabilities: bool
    save_raw_logprobs: bool


class Logging(Settings):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    progress_bar: bool


def resolve_teacher_model(name: str) -> Path:
    path = Path(name).expanduser()
    if len(path.parts) == 1 and not path.exists():
        installed = Path(sys.prefix) / "share" / "egogap" / path
        if installed.is_dir():
            path = installed
    return path.resolve()


class TeacherSettings(Settings):
    model: str
    dtype: Literal["bfloat16", "float16", "auto"]
    gpu: str
    gpu_memory_utilization: (
        MemoryFraction | dict[Literal["qwen8b", "qwen32b", "rynn9b"], MemoryFraction]
    )
    max_model_len: PositiveInt
    prefix_caching: bool
    max_num_seqs: PositiveInt | None
    max_num_batched_tokens: PositiveInt | None
    context: Context
    annotation: Annotation
    grid: GridSettings
    inference: Inference
    scoring: Scoring

    @field_validator("model", mode="before")
    @classmethod
    def model_name(cls, value):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Set teacher.model to a model name or local directory")
        name = str(value).strip()
        if name in MODEL_NAMES:
            return name
        return str(resolve_teacher_model(name))

    @property
    def model_path(self) -> Path:
        """Resolve the current shorthand after YAML, environment and Python overrides."""
        if self.model in MODEL_NAMES:
            return resolve_teacher_model(MODEL_NAMES[self.model])
        return Path(self.model)

    @property
    def memory_fraction(self) -> float:
        # Resolve after all overrides, including EgoGap(model=..., config=cfg).
        budget = self.gpu_memory_utilization
        if isinstance(budget, float):
            return budget
        folder = self.model_path.name
        for key, name in MODEL_NAMES.items():
            if folder == name:
                return budget.get(key, 0.88)
        return 0.88

    @field_validator("gpu", mode="before")
    @classmethod
    def gpu_ids(cls, value):
        ids = [x.strip() for x in str(value).split(",")]
        if any(not x.isdecimal() for x in ids) or len(set(map(int, ids))) != len(ids):
            raise ValueError("Specify distinct GPU IDs such as 0 or 0,1")
        return ",".join(str(int(x)) for x in ids)


class EVPSettings(Settings):
    backbone: Path
    clip_dir: Path


class StudentTraining(Settings):
    epochs: PositiveInt
    batch_size: PositiveInt
    lr: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    flip: bool
    seed: NonNegativeInt


class StudentSettings(Settings):
    model: str
    device: str = Field(pattern=r"^(auto|cpu|cuda(:[0-9]+)?|mps)$")
    checkpoint: Path | None
    sigma: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    evp: EVPSettings
    train: StudentTraining

    @field_validator("model")
    @classmethod
    def known_model(cls, name):
        from .student.registry import MODELS

        if name not in MODELS:
            raise ValueError(f"Unknown student.model {name!r}. Choose from {sorted(MODELS)}")
        return name


class RunConfig(Settings):
    """Saved Teacher runs are independent of Student settings."""

    teacher: TeacherSettings
    visualization: Visualization
    output: Output
    logging: Logging


class Config(RunConfig):
    student: StudentSettings

    def save(self, path: str | Path) -> Path:
        """Export resolved settings to a new YAML file."""
        destination = Path(path).expanduser()
        with destination.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(self.model_dump(mode="json"), stream, sort_keys=False)
        return destination

    @staticmethod
    def from_run(run: Path) -> RunConfig:
        """Load the saved snapshot independently of the current defaults."""
        return RunConfig.model_validate(yaml.safe_load((run / "config.yaml").read_text()))


def merge(base, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value


def load_config(path: str | Path | dict | RunConfig | None = None, overrides=None) -> Config:
    """Build independent settings from defaults and optional YAML, dict or Config."""
    if isinstance(path, RunConfig):
        path = path.model_dump()
    raw = yaml.safe_load((PACKAGE / "configs/default.yaml").read_text())
    for section in ("teacher", "student"):
        if model := os.environ.get(f"EGOGAP_{section.upper()}_MODEL"):
            raw[section]["model"] = model
    if path is not None:
        try:
            user = (
                deepcopy(path)
                if isinstance(path, dict)
                else yaml.safe_load(Path(path).expanduser().read_text())
            )
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(user, dict):
            raise ValueError("Config must be a YAML mapping")
        merge(raw, user)
    merge(raw, overrides or {})
    cfg = Config.model_validate(raw)
    cfg.output.root = cfg.output.root.expanduser().resolve()
    student = cfg.student
    if student.checkpoint is not None:
        student.checkpoint = student.checkpoint.expanduser().resolve()
    student.evp.backbone = student.evp.backbone.expanduser().resolve()
    student.evp.clip_dir = student.evp.clip_dir.expanduser().resolve()
    return cfg
