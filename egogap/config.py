"""Validated defaults, user overrides, and effective run settings."""

import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AfterValidator,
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
LocalPath = Annotated[Path, AfterValidator(lambda p: p.expanduser().resolve())]


class Settings(BaseModel):
    """Required options live in default.yaml. Advanced options carry their defaults here."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Context(Settings):
    sampling: Literal["uniform", "three_signal"]
    num_frames: PositiveInt
    max_long_side: PositiveInt = 448

    @model_validator(mode="after")
    def sampling_options(self):
        if self.sampling == "three_signal" and self.num_frames < 2:
            raise ValueError("three_signal requires teacher.context.num_frames >= 2 for endpoints")
        return self


class Annotation(Settings):
    stride: PositiveInt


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
    color: tuple[Pixel, Pixel, Pixel] = BOX_COLORS["green"]
    width: PositiveInt | None = None  # Use the source cell size when omitted.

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
    min_cell_px: PositiveInt = 16
    max_long_side: Annotated[int, Field(ge=224)] = 640
    box: Box = Field(default_factory=Box)


class Inference(Settings):
    batch_size: PositiveInt | None = None  # Submit a whole frame by default.
    logprobs: Annotated[int, Field(ge=5, le=20)] = 20


class Scoring(Settings):
    min_probability_mass: Unit = 0.95
    max_retries: NonNegativeInt = 1


class Visualization(Settings):
    enabled: bool
    colormap: str = "inferno"
    overlay_alpha: Unit = 0.55
    save_frame_preview: bool = True
    save_query_examples: bool = True
    save_all_queries: bool = False
    export_video: bool = True
    export_html: bool = True


class Output(Settings):
    save_rgb: bool = False
    save_probabilities: bool = True
    save_raw_logprobs: bool = False


class EndEffector(Settings):
    """Label projected cells and control their visibility independently of the task."""

    preprocessing: Literal["none", "grid", "dilate", "inherit"] = "none"
    margin_px: int = Field(default=0, ge=0, strict=True)

    @property
    def enabled(self):
        return self.preprocessing != "none"

    @model_validator(mode="before")
    @classmethod
    def legacy_switch(cls, values):
        # Older runs folded projected cells into the task before rendering.
        if not isinstance(values, dict) or "enabled" not in values:
            return values
        values = dict(values)
        enabled = values.pop("enabled")
        if enabled is not True and enabled is not False:
            raise ValueError("end_effector.enabled must be a boolean")
        if not enabled:
            values["preprocessing"] = "none"
        elif values.get("preprocessing", "none") == "none":
            values["preprocessing"] = "inherit"
        return values

    @field_validator("preprocessing", mode="before")
    @classmethod
    def null_disables_projection(cls, mode):
        return "none" if mode is None else mode


class Logging(Settings):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    progress_bar: bool = True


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
    gpu_memory_utilization: Annotated[float, Field(gt=0, le=1, strict=True)]
    context: Context
    annotation: Annotation
    grid: GridSettings
    max_model_len: PositiveInt = 16384
    max_num_seqs: PositiveInt | None = None
    max_num_batched_tokens: PositiveInt | None = None
    inference: Inference = Field(default_factory=Inference)
    scoring: Scoring = Field(default_factory=Scoring)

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
    def use_eager(self):
        return self.model_path.name in (MODEL_NAMES["qwen32b"], MODEL_NAMES["rynn9b"])

    @property
    def scheduler_limits(self):
        """Limit prefill on a single 80 GB GPU. Otherwise use the vLLM defaults."""
        limits = {}
        if self.use_eager:
            limits.update(max_num_seqs=16, max_num_batched_tokens=4096)
        for key in ("max_num_seqs", "max_num_batched_tokens"):
            if (value := getattr(self, key)) is not None:
                limits[key] = value
        return limits

    @field_validator("gpu", mode="before")
    @classmethod
    def gpu_ids(cls, value):
        ids = [x.strip() for x in str(value).split(",")]
        if any(not x.isdecimal() for x in ids) or len(set(map(int, ids))) != len(ids):
            raise ValueError("Specify distinct GPU IDs such as 0 or 0,1")
        return ",".join(str(int(x)) for x in ids)


class EVPSettings(Settings):
    backbone: LocalPath | None = None
    clip_dir: LocalPath | None = None


class QwenVLSettings(Settings):
    model_dir: LocalPath | None = None


class StudentTraining(Settings):
    epochs: PositiveInt
    batch_size: PositiveInt
    lr: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    flip: bool
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.01
    seed: NonNegativeInt = 1222


class StudentSettings(Settings):
    model: str
    preprocessing: Literal["dilate", "soft", "grid", "none"]
    device: str = Field(pattern=r"^(auto|cpu|cuda(:[0-9]+)?|mps)$")
    checkpoint: LocalPath | None
    train: StudentTraining
    sigma: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 4.0
    evp: EVPSettings = Field(default_factory=EVPSettings)
    qwen_vl: QwenVLSettings = Field(default_factory=QwenVLSettings)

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
    end_effector: EndEffector = Field(default_factory=EndEffector)
    visualization: Visualization
    output: Output = Field(default_factory=Output)
    logging: Logging = Field(default_factory=Logging)

    @staticmethod
    def from_run(run: Path) -> "RunConfig":
        """Load the saved snapshot independently of the current defaults."""
        return RunConfig.model_validate(yaml.safe_load((run / "config.yaml").read_text()))


class StudentConfig(Settings):
    """The parts of the shared YAML relevant to a Student."""

    student: StudentSettings
    end_effector: EndEffector = Field(default_factory=EndEffector)


class Config(RunConfig):
    student: StudentSettings

    def save(self, path: str | Path) -> Path:
        """Export the common settings plus any non-default advanced options."""
        destination = Path(path).expanduser()
        with destination.open("x", encoding="utf-8") as stream:
            values = self.model_dump(mode="json", exclude_defaults=True)
            # Show the shared option even when saving a config with it disabled.
            values["end_effector"] = self.end_effector.model_dump(mode="json")
            yaml.safe_dump(values, stream, sort_keys=False)
        return destination


def merge(base, changes):
    for key, value in changes.items():
        if key == "end_effector":
            # Normalize this layer before merging so later mode overrides win
            # even when an older YAML file used the boolean switch.
            value = EndEffector.legacy_switch(value)
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value


def _load(path, overrides, schema):
    """Apply the same precedence for the full file and the two role-specific views."""
    if isinstance(path, (RunConfig, StudentConfig)):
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
    # Drop only known sections owned by the other role. Typos at the root
    # and in every active section must still fail validation.
    for name in Config.model_fields.keys() - schema.model_fields.keys():
        raw.pop(name, None)
    return schema.model_validate(raw)


def load_config(path: str | Path | dict | RunConfig | None = None, overrides=None) -> Config:
    """Validate the complete configuration, including both models."""
    return _load(path, overrides, Config)


def load_teacher_config(path=None, overrides=None) -> RunConfig:
    return _load(path, {"teacher": overrides or {}}, RunConfig)


def load_student_config(path=None, overrides=None) -> StudentConfig:
    return _load(path, {"student": overrides or {}}, StudentConfig)
