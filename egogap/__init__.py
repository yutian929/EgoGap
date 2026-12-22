"""EgoGap offline hindsight teacher."""

from importlib.metadata import PackageNotFoundError, version

from .api import EgoGap, resume
from .config import Config, load_config
from .result import Result
from .sampling import sample_context

try:
    __version__ = version("egogap")
except PackageNotFoundError:
    __version__ = "0+source"

__all__ = ["Config", "EgoGap", "Result", "load_config", "resume", "sample_context"]
