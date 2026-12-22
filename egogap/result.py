"""Read a completed run without importing any GPU libraries."""

import shutil
from pathlib import Path

import numpy as np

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
        self.frame_indices = np.load(folder / "frame_indices.npy")
        self.timestamps = np.load(folder / "timestamps.npy")
        probs = folder / "probabilities.npy"
        self.probabilities = np.load(probs) if probs.exists() else None

    @property
    def context_indices(self):
        """Source frames shown to the teacher, distinct from the frames it labels."""
        return read_json(self.path / "context/sampling.json")["frames_indices"]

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
