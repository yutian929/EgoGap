"""Read a completed run without importing any GPU libraries."""

import shutil
from pathlib import Path

import numpy as np

from .config import EndEffector, RunConfig, load_teacher_config
from .end_effector import check_mask, end_effector_cells, render_teacher
from .video import Video, sha256
from .writer import read_json


class Result:
    """Ordered labels and the files used to reproduce and visualize them."""

    def __init__(self, path, *, _temporary=None):
        self.path = Path(path).resolve(strict=True)
        self._temporary = _temporary
        if read_json(self.path / "progress.json")["phase"] != "complete":
            raise ValueError("Incomplete run. Call egogap.resume(path) before loading this result.")
        folder = self.path / "labels"
        self.relevance = np.load(folder / "relevance.npy")
        self.valid_mask = np.load(folder / "valid_mask.npy")
        self.raw_relevance = self.relevance
        self.end_effector_cells = None
        if "end_effector_sha256" in read_json(self.path / "metadata.json"):
            self.raw_relevance = np.load(folder / "raw_relevance.npy")
            self.end_effector_cells = np.load(folder / "end_effector_cells.npy")
        self.frame_indices = np.load(folder / "frame_indices.npy")
        self.timestamps = np.load(folder / "timestamps.npy")
        probs = folder / "probabilities.npy"
        self.probabilities = np.load(probs) if probs.exists() else None

    @property
    def context_indices(self):
        """Source frames shown to the teacher, distinct from the frames it labels."""
        return read_json(self.path / "context/sampling.json")["frames_indices"]

    def render_rgb(self, *, config=None, end_effector_mask=None):
        """Return uint8 [N,H,W,3] in frame_indices order. Task cells use dilate.

        Reuse the run's end_effector settings and selected masks, or render an older
        result with config= and a bool [T,H,W] mask for the full source video.
        This never edits the saved labels or writes to the run.
        """
        meta = read_json(self.path / "metadata.json")
        video = Video.from_metadata(meta["video"], self.path)
        ids = self.frame_indices.tolist()
        if ids != meta["indices"] or len(ids) != len(self.relevance):
            raise ValueError("frame_indices disagree with Teacher metadata")
        hw = (video.height, video.width)
        settings = EndEffector()
        if config is not None:
            settings = load_teacher_config(config).end_effector
        elif self.end_effector_cells is not None:
            settings = RunConfig.from_run(self.path).end_effector
        cells = None
        if settings.enabled:
            if end_effector_mask is not None:
                masks = check_mask(end_effector_mask, (video.count, *hw))[ids]
            else:
                path = self.path / "end_effector_mask.npy"
                if not path.is_file() or sha256(path) != meta.get("end_effector_sha256"):
                    raise ValueError("Missing or changed end_effector_mask. Pass the source masks.")
                masks = check_mask(np.load(path, mmap_mode="r"), (len(ids), *hw))
            if config is None and end_effector_mask is None:
                cells = self.end_effector_cells
            else:
                cells = end_effector_cells(
                    masks, self.relevance.shape[-2:], margin_px=settings.margin_px
                )
        if sha256(video.path) != video.sha256:
            raise ValueError("Teacher RGB source changed")
        output = np.empty((len(ids), *hw, 3), dtype=np.uint8)
        for row, (_, image) in enumerate(video.frames(ids)):
            output[row] = render_teacher(
                np.asarray(image),
                self.raw_relevance[row],
                end_effector_cells=None if cells is None else cells[row],
                end_effector_preprocessing=settings.preprocessing,
            )
        return output

    def save(self, directory):
        """Save the complete run, including the RGB snapshot for array inputs."""
        destination = Path(directory).expanduser().resolve()
        if destination == self.path:
            return self.path
        if self.path in destination.parents:
            raise ValueError("Choose an output directory outside the source run")
        shutil.copytree(self.path, destination)
        if self._temporary is not None:
            self.path = destination
            self._temporary.cleanup()
            self._temporary = None
        return destination

    def visualize(self, directory=None):
        """Export an interactive HTML report and MP4s. Return the HTML path."""
        from .visualization.report import visualize

        return visualize(self.path if directory is None else self.save(directory))
