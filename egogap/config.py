"""Validated defaults, user overrides, and effective run settings."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, field_validator

ROOT = Path(__file__).resolve().parents[1]
Unit = Annotated[float, Field(ge=0, le=1)]
Pixel = Annotated[int, Field(ge=0, le=255)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Model(Settings):
    path: Path
    dtype: Literal["bfloat16", "float16", "auto"]
    gpu: str
    gpu_memory_utilization: Annotated[float, Field(gt=0, le=1)]
    max_model_len: PositiveInt
    prefix_caching: bool

    @field_validator("gpu", mode="before")
    @classmethod
    def gpu_ids(cls, value):
        ids = [x.strip() for x in str(value).split(",")]
        if any(not x.isdecimal() for x in ids) or len(set(map(int, ids))) != len(ids):
            raise ValueError("Specify distinct GPU IDs such as 0 or 0,1")
        return ",".join(str(int(x)) for x in ids)


class Context(Settings):
    sampling: Literal["uniform", "manual"]
    num_frames: PositiveInt
    max_long_side: PositiveInt
    frame_indices: list[NonNegativeInt] | None


class Annotation(Settings):
    stride: PositiveInt
    frames: list[NonNegativeInt] | None
    start_frame: NonNegativeInt
    end_frame: PositiveInt | None


class Box(Settings):
    color: tuple[Pixel, Pixel, Pixel]
    width: PositiveInt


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

    @field_validator("levels")
    @classmethod
    def validate_levels(cls, value):
        if value != list("ABCDE"):
            raise ValueError("The teacher rubric requires A through E in order")
        return value

    @field_validator("weights")
    @classmethod
    def validate_weights(cls, value):
        if len(value) != 5 or sorted(value) != value:
            raise ValueError("Provide five non-decreasing weights")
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


class Config(Settings):
    model: Model
    context: Context
    annotation: Annotation
    grid: GridSettings
    inference: Inference
    scoring: Scoring
    visualization: Visualization
    output: Output
    logging: Logging

    @classmethod
    def from_run(cls, run: Path):
        """Load the saved snapshot independently of the current defaults."""
        return cls.model_validate(yaml.safe_load((run / "config.yaml").read_text()))


def merge(base, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value


def load_config(path=None, overrides=None):
    raw = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    if path:
        user = yaml.safe_load(Path(path).read_text())
        if not isinstance(user, dict):
            raise ValueError("Config must be a YAML mapping")
        merge(raw, user)
    merge(raw, overrides or {})
    cfg = Config.model_validate(raw)
    cfg.model.path = (ROOT / cfg.model.path.expanduser()).resolve()
    cfg.output.root = (ROOT / cfg.output.root.expanduser()).resolve()
    return cfg
