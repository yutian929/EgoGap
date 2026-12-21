"""Stream video in presentation order. Context and targets are independent."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class Video:
    path: Path
    width: int
    height: int
    fps: float
    timestamps: list[float]
    pts: list[int | None]
    time_base: str
    fallback_count: int
    sha256: str

    @classmethod
    def from_metadata(cls, info):
        return cls(**{**info, "path": Path(info["path"])})

    @property
    def count(self):
        return len(self.timestamps)

    @classmethod
    def inspect(cls, path):
        path = Path(path).resolve(strict=True)
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("Input has no video stream")
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 0)
            if fps <= 0:
                raise ValueError("Missing video frame rate")
            times, pts = [], []
            missing = 0
            size = None
            for frame in container.decode(video=0):
                if size is None:
                    size = frame.width, frame.height
                if (frame.width, frame.height) != size:
                    raise ValueError("Changing frame size is unsupported")
                pts.append(frame.pts)
                t = frame.time
                if t is None:
                    missing += 1
                    t = times[-1] + 1 / fps if times else 0.0
                times.append(float(t))
            if not times:
                raise ValueError("No frames decoded")
            return cls(path, *size, fps, times, pts, str(stream.time_base), missing, sha256(path))

    def targets(self, cfg):
        if cfg.frames is not None:
            return checked_indices(cfg.frames, self.count, "annotation.frames")
        stop = self.count if cfg.end_frame is None else cfg.end_frame
        if stop > self.count or cfg.start_frame >= stop:
            raise ValueError(f"Invalid annotation range for {self.count} frames")
        return list(range(cfg.start_frame, stop, cfg.stride))

    def context_indices(self, cfg):
        if cfg.sampling == "manual":
            return checked_indices(cfg.frame_indices, self.count, "context.frame_indices")
        return (
            np.linspace(0, self.count - 1, min(cfg.num_frames, self.count))
            .round()
            .astype(int)
            .tolist()
        )

    def frames(self, indices):
        if not indices:
            return
        pending = iter(indices)
        want = next(pending)
        with av.open(str(self.path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i == want:
                    yield i, frame.to_image().convert("RGB")
                    want = next(pending, None)
                    if want is None:
                        return
        raise OSError(f"Failed to decode expected frame {want}")

    def context(self, cfg):
        ids = self.context_indices(cfg)
        scale = min(1.0, cfg.max_long_side / max(self.width, self.height))
        size = tuple(max(1, round(x * scale)) for x in (self.width, self.height))
        images = [im.resize(size, Image.Resampling.BICUBIC) for _, im in self.frames(ids)]
        data = np.stack([np.asarray(im, dtype=np.uint8) for im in images])
        info = {
            "fps": self.fps,
            "total_num_frames": self.count,
            "frames_indices": ids,
            "video_backend": "pyav",
            "do_sample_frames": False,
        }
        return data, info


def checked_indices(indices, count, name):
    if (
        not indices
        or list(indices) != sorted(set(indices))
        or indices[0] < 0
        or indices[-1] >= count
    ):
        raise ValueError(f"{name} must be nonempty, unique, ascending, within [0, {count - 1}]")
    return list(indices)
