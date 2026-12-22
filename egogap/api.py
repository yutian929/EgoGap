"""A small public API over the shared checkpoint and inference pipeline."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import finalize

from .config import Config, load_config
from .parallel import WorkerPool
from .pipeline import execute
from .result import Result
from .sampling import Trajectory, sample_context
from .video import Video


class EgoGap:
    """Annotate sequential demonstrations. Use as a context manager to release GPU workers."""

    def __init__(self, model=None, *, gpu=None, grid=None, config=None):
        options = {"model": model, "gpu": gpu}
        if grid is not None:
            cols, rows = grid
            options["grid"] = {"cols": cols, "rows": rows}
        overrides = {k: v for k, v in options.items() if v is not None}
        self._cfg = load_config(config, {"teacher": overrides})
        self._pool = WorkerPool()
        finalize(self, self._pool.close)

    @property
    def config(self):
        """Teacher settings before per-call overrides."""
        return self._cfg.teacher.model_copy(deep=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release any resident workers. A new annotation can start them again."""
        self._pool.close()

    def annotate(
        self,
        frames,
        instruction,
        *,
        fps=None,
        trajectory: Trajectory | None = None,
        target_frames=None,
        output=None,
    ):
        """Label a video path, uint8 RGB array [T,H,W,3], or list of PIL images.

        Provide fps for arrays/images. target_frames selects source frames to label
        independently of full-video context. Give output to persist resumable progress.
        Otherwise the Result owns a temporary run until saved or garbage collected.

        For teacher.context.sampling="three_signal", pass trajectory as a mapping of
        arm names to (pose, hand) pairs aligned to every frame. The other
        samplers ignore trajectory. Only the selected images go to the VLM.
        """
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Provide a nonempty instruction")
        cfg = self._cfg.model_copy(deep=True)
        teacher = cfg.teacher
        # Freeze the effective fraction in the run snapshot for reproducible resume.
        teacher.gpu_memory_utilization = teacher.memory_fraction
        if target_frames is not None:
            teacher.annotation.frames = list(target_frames)
        is_video = isinstance(frames, (str, os.PathLike))
        if is_video:
            if fps is not None:
                raise ValueError("Video paths already contain timing information. Omit fps.")
            frames = Path(frames).expanduser().resolve(strict=True)
            if not frames.is_file():
                raise ValueError(f"Expected a video file: {frames}")
        # Resolve trajectory-dependent indices once in the parent, before creating
        # a run, copying the RGB array or loading workers. Never cache arm data
        # on the teacher, which may be reused for other episodes.
        context_ids = None
        if teacher.context.sampling == "three_signal":
            if is_video:
                frames = Video.inspect(frames)
                count, fps = frames.count, frames.fps
            else:
                count = len(frames)
            context_ids = sample_context(teacher.context, count, fps=fps, trajectory=trajectory)
        if not (teacher.model_path / "config.json").is_file():
            raise ValueError(
                f"Model not found at {teacher.model_path}. Set teacher.model, "
                "EGOGAP_TEACHER_MODEL or model= to qwen8b, qwen32b, rynn9b "
                "or a local model directory."
            )
        temporary = None
        if output is None:
            temporary = TemporaryDirectory(prefix="egogap-")
            run = Path(temporary.name).resolve()
            cfg.visualization.enabled = False
        else:
            run = Path(output).expanduser().resolve()
            run.mkdir(parents=True, exist_ok=False)
        try:
            source = frames if is_video else Video.snapshot(run, frames, fps)
            execute(run, cfg, source, instruction.strip(), pool=self._pool, context_ids=context_ids)
            return Result(run, _temporary=temporary)
        except BaseException:
            if temporary:
                temporary.cleanup()
            raise


def resume(directory, *, gpu=None):
    """Resume using the saved configuration, optionally changing GPU IDs."""
    run = Path(directory).expanduser().resolve(strict=True)
    cfg = Config.from_run(run)
    if gpu is not None:
        cfg.teacher.gpu = gpu
    execute(run, cfg)
    return Result(run)
