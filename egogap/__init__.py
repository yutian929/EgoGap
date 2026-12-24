"""EgoGap offline hindsight teacher and single-frame student."""

from importlib.metadata import PackageNotFoundError, version

from .api import EgoGap, resume
from .config import Config, load_config
from .end_effector import apply_end_effector, end_effector_cells
from .result import Result
from .sampling import sample_context
from .student import Student

try:
    __version__ = version("egogap")
except PackageNotFoundError:
    __version__ = "0+source"

__all__ = [
    "Config",
    "EgoGap",
    "Result",
    "Student",
    "apply_end_effector",
    "end_effector_cells",
    "load_config",
    "resume",
    "sample_context",
]
