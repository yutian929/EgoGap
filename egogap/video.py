"""Stream video in presentation order. Context and targets are independent."""

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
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
    kind: str = "video"

    @classmethod
    def from_metadata(cls, info, run):
        # Store array inputs relative to the run so saved runs can move.
        return cls(**{**info, "path": run / info["path"]})

    @classmethod
    def snapshot(cls, run, frames, fps):
        """Persist raw RGB once for deterministic, independently readable GPU shards."""
        if fps is None or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("RGB input requires a positive, finite fps")
        if isinstance(frames, (list, tuple)):
            if not frames or not all(isinstance(im, Image.Image) for im in frames):
                raise ValueError("Expected a nonempty list of PIL images")
            if any(im.size != frames[0].size for im in frames):
                raise ValueError("All PIL images must have the same size")
            shape = (len(frames), frames[0].height, frames[0].width, 3)
        elif isinstance(frames, np.ndarray):
            shape = frames.shape
            if frames.dtype != np.uint8 or len(shape) != 4 or shape[3] != 3 or not all(shape):
                raise ValueError("Expected nonempty uint8 RGB frames of shape [T, H, W, 3]")
        else:
            raise TypeError("Expected a video path, uint8 RGB array, or list of PIL images")
        count, h, w, _ = shape
        source = run / "input.npy"
        if isinstance(frames, np.ndarray):
            np.save(source, frames, allow_pickle=False)
        else:
            out = np.lib.format.open_memmap(source, mode="w+", dtype=np.uint8, shape=shape)
            for i, frame in enumerate(frames):
                out[i] = np.asarray(frame.convert("RGB"))
            del out
        fps = float(fps)
        return cls(
            source,
            w,
            h,
            fps,
            [i / fps for i in range(count)],
            list(range(count)),
            str(Fraction(1 / fps).limit_denominator(1_000_000)),
            0,
            sha256(source),
            "rgb",
        )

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
        if self.kind == "rgb":
            data = np.load(self.path, mmap_mode="r", allow_pickle=False)
            for i in indices:
                yield i, Image.fromarray(data[i])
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
