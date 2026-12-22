"""Read completed Teacher results, retaining the original source-frame alignment."""

import os
from dataclasses import dataclass
from itertools import batched

import numpy as np

from ..result import Result
from ..sampling import checked_indices
from ..video import Video, sha256
from ..writer import read_json


@dataclass
class Episode:
    result: Result  # Keeps temporary runs alive until the last RGB batch has been read.
    video: Video
    instruction: str

    @classmethod
    def load(cls, source):
        result = source if isinstance(source, Result) else Result(source)
        path = result.path
        meta = read_json(path / "metadata.json")
        video = Video.from_metadata(meta["video"], path)
        instruction = meta["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Missing instruction in {path}")
        ids = result.frame_indices
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError(f"Expected 1D integer frame_indices in {path}")
        if checked_indices(ids.tolist(), video.count, "frame_indices") != meta["indices"]:
            raise ValueError(f"frame_indices disagree with Teacher metadata in {path}")
        scores, valid = result.relevance, result.valid_mask
        grid = read_json(path / "grid_config.json")
        if (
            scores.ndim != 3
            or scores.shape[0] != len(ids)
            or scores.shape[1:] != (grid["rows"], grid["cols"])
            or scores.shape != valid.shape
            or valid.dtype != np.bool_
        ):
            raise ValueError(f"Invalid Teacher label or valid_mask shape in {path}")
        values = scores[valid]
        if not (np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()):
            raise ValueError(f"Expected finite valid labels in [0,1] in {path}")
        if sha256(video.path) != video.sha256:
            raise ValueError(f"Teacher RGB source changed: {video.path}")
        return cls(result, video, instruction.strip())

    @property
    def grid(self):
        return self.result.relevance.shape[1:]

    @property
    def rows(self):
        return np.flatnonzero(self.result.valid_mask.any(axis=(1, 2)))

    def batches(self, batch_size):
        # Decode in source order even when only a few frames have labels.
        rows = self.rows
        ids = self.result.frame_indices[rows].tolist()
        for i, batch in enumerate(batched(self.video.frames(ids), batch_size)):
            selected = rows[i * batch_size : (i + 1) * batch_size]
            rgb = np.stack([np.asarray(image) for _, image in batch])
            yield rgb, self.result.relevance[selected], self.result.valid_mask[selected]


def episodes(sources):
    if isinstance(sources, (str, os.PathLike, Result)):
        sources = [sources]
    items = [Episode.load(source) for source in sources]
    if not any(len(item.rows) for item in items):
        raise ValueError("Provide completed Teacher results with at least one valid label")
    return items
