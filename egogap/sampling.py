"""Fixed-budget context selection from synchronized pose and hand trajectories.

Motion channels follow ERVLA B.1 (2606.03784). The symbolic segmentation
extends ProTracer III-B.1 (2609.21369) with rotation. Inspired by OmniHOI
(2610.10855) we spread samples over motion, using a weighted temporal
k-median with fixed endpoints instead of equal acceleration quantiles.
The importance function and selection objective are specific to EgoGap.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike

from .config import Context

type Trajectory = Mapping[str, tuple[ArrayLike, ArrayLike]]


@dataclass(frozen=True)
class MotionSettings:
    fps: float = 30.0  # Synchronized RGB/pose rate
    penalty: float = 2.0
    minimum_seconds: float = 0.2
    mm_floor: float = 0.5
    degree_floor: float = 0.2
    hand_floor: float = 0.001


_DEFAULT_MOTION = MotionSettings()


def motion_signals(pose, hand):
    """Pose in metres + unit quaternion. Hand channels on a common [0,1] scale."""
    pose = np.asarray(pose, dtype=float)
    hand = np.asarray(hand, dtype=float)
    if pose.ndim != 2 or pose.shape[1] != 7 or not len(pose):
        raise ValueError("Expected nonempty [T,7] TCP poses")
    if hand.ndim == 1:
        hand = hand[:, None]
    if hand.ndim != 2 or hand.shape[0] != len(pose) or hand.shape[1] < 1:
        raise ValueError("Expected one scalar or vector hand reading per pose")
    if not (np.isfinite(pose).all() and np.isfinite(hand).all()):
        raise ValueError("Missing or non-finite trajectory values")
    norms = np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise ValueError("Zero quaternion")
    q = pose[:, 3:] / norms
    dots = np.abs(np.sum(q[1:] * q[:-1], axis=1))
    angle = np.r_[0.0, np.degrees(2 * np.arccos(np.clip(dots, 0, 1)))]
    mm = np.r_[0.0, np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1) * 1000]
    change = np.diff(hand, axis=0, prepend=hand[:1])
    # Only scalar aperture has an open/close sign. Vector inputs need
    # per-joint calibration upstream. Activity alone never proves contact.
    dh = change[:, 0] if hand.shape[1] == 1 else np.sqrt(np.mean(change**2, axis=1))
    return np.column_stack((mm, angle, dh))


class ModalCost:
    """Sum, over channels, of non-modal frame counts in [start, end)."""

    def __init__(self, symbols):
        symbols = np.asarray(symbols)
        if symbols.ndim != 2 or not np.isin(symbols, (-1, 0, 1)).all():
            raise ValueError("Expected [T,C] symbols in {-1,0,1}")
        self.n = len(symbols)
        counts = symbols[:, :, None] == np.array([-1, 0, 1])
        self.prefix = np.zeros((self.n + 1, symbols.shape[1], 3), dtype=np.int64)
        np.cumsum(counts, axis=0, out=self.prefix[1:])

    def counts(self, start, end):
        return self.prefix[end] - self.prefix[start]

    def __call__(self, start, end):
        counts = self.counts(start, end)
        return (end - start) * counts.shape[-2] - counts.max(axis=-1).sum(axis=-1)

    def mode(self, start, end):
        # A tie with the neutral state is resolved to neutral.
        counts = self.counts(start, end)
        return np.where(counts[:, 1] == counts.max(axis=1), 0, counts.argmax(axis=1) - 1)


def pelt(cost: ModalCost, penalty: float, minimum: int):
    """Exact minimum-cost PELT with jump=1. Each cut starts the next segment.

    A dominated start at t can be dropped only at t+minimum, when t is
    a legal alternative. Keeping it until then matters for short pauses.
    """
    if minimum < 1 or penalty < 0:
        raise ValueError("Invalid PELT settings")
    n = cost.n
    if n < 2 * minimum:
        return []
    best = np.full(n + 1, np.inf)
    best[0] = -penalty
    previous = np.zeros(n + 1, dtype=int)
    expires = np.full(n + 1, n + 1, dtype=int)
    starts = np.empty(0, dtype=int)
    for t in range(minimum, n + 1):
        s = t - minimum
        starts = starts[expires[starts] > t]
        if np.isfinite(best[s]):
            starts = np.append(starts, s)
        unpenalized = best[starts] + cost(starts, t)
        j = int(unpenalized.argmin())
        best[t] = unpenalized[j] + penalty
        previous[t] = starts[j]
        dominated = starts[unpenalized > best[t]]
        expires[dominated] = np.minimum(expires[dominated], t + minimum)
    cuts = []
    t = int(previous[n])
    while t:
        cuts.append(t)
        t = int(previous[t])
    return cuts[::-1]


def importance(arms: Trajectory, cfg=_DEFAULT_MOTION, *, frame_count=None):
    """Build one importance curve. Each arm contributes [xyz, angle, hand].

    Input is a mapping from arm name to (pose[T,7], hand[T] or hand[T,D]).
    Use metres, unit quaternions and hand channels calibrated to [0,1] by
    their physical ranges. All streams have to share the RGB frame clock.
    """
    params = np.array(
        [cfg.fps, cfg.minimum_seconds, cfg.penalty, cfg.mm_floor, cfg.degree_floor, cfg.hand_floor],
        float,
    )
    if not np.isfinite(params).all() or cfg.fps <= 0 or (params[1:] < 0).any():
        raise ValueError("Expected positive fps and non-negative, finite CPD settings")
    minimum = max(1, round(cfg.fps * cfg.minimum_seconds))
    floors = params[-3:] * (30.0 / cfg.fps)
    if not isinstance(arms, Mapping) or not arms or not all(isinstance(k, str) for k in arms):
        raise ValueError("trajectory must map arm names to (pose, hand) pairs")
    channels = []
    for name in sorted(arms):
        pair = arms[name]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"trajectory[{name!r}] must be a (pose, hand) pair")
        pose, hand = pair
        try:
            hand = np.asarray(hand, dtype=float)
            signal = motion_signals(pose, hand)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid trajectory for {name!r}: {exc}") from exc
        if frame_count is not None and len(signal) != frame_count:
            raise ValueError(
                f"trajectory[{name!r}] has {len(signal)} samples for {frame_count} video frames. "
                "Align pose and hand to every source frame before sampling."
            )
        if np.min(hand) < -1e-6 or np.max(hand) > 1 + 1e-6:
            raise ValueError("Normalize hand channels to [0,1] using their calibrated ranges")
        channels.append(np.where(np.abs(signal) > floors, signal, 0.0))
    if not channels or len({len(v) for v in channels}) != 1:
        raise ValueError("Expected synchronized non-empty arm signals")
    x = np.stack(channels, axis=1)
    length = len(x)
    codes = np.sign(x).reshape(length, -1).astype(np.int8)
    cost = ModalCost(codes)
    cuts = pelt(cost, cfg.penalty, minimum) if codes.any() else []
    bounds = [0, *cuts, length]
    gains = np.zeros(length)
    for a, b, c in zip(bounds, bounds[1:], bounds[2:]):
        gains[b] = cost(a, c) - cost(a, b) - cost(b, c)

    # Merge the two arms only after taking magnitudes. A closed left hand
    # and an opening right hand must never cancel. Weak isolated jitter
    # should not receive a full channel's weight after normalization.
    raw = np.column_stack((np.abs(x).sum(axis=1), gains))
    scale = np.maximum(raw.sum(axis=0), np.r_[minimum * floors, 0.0])
    parts = raw / np.where(scale > 0, scale, 1.0)
    mass = parts.sum(axis=1)
    if mass.sum():
        mass /= mass.sum()
    return {"weights": mass, "components": parts, "cuts": cuts, "gain": gains, "signals": x}


def _budget(n, length):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("N must be an integer >= 2 to reserve the endpoints")
    return min(int(n), length)


def select_weighted(weights, n):
    """Minimize sum_t weight[t] * distance to the nearest chosen frame.

    For consecutive selected frames i < j the closest frame to an interior
    t must be i or j. Thus the edge cost splits at floor((i+j)/2) and is
    available from two prefix sums. A path of n-1 edges from 0 to T-1
    gives exactly n unique, ordered frames.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Expected a finite, non-negative weight vector")
    t = len(w)
    k = _budget(n, t)
    if k == t:
        return list(range(t))
    if k == 2:
        return [0, t - 1]
    if not w.any():
        return np.linspace(0, t - 1, k).round().astype(int).tolist()

    # A tiny uniform mass breaks ties in empty regions. This is part of
    # the objective and does not allocate any fixed number of time anchors.
    w = w / w.sum() + 1e-6 / t
    mass = w.cumsum()
    moment = (w * np.arange(t)).cumsum()

    def edge(i, j):
        h = (i + j) // 2
        return (
            moment[h]
            - moment[i]
            - i * (mass[h] - mass[i])
            + j * (mass[j] - mass[h])
            - (moment[j] - moment[h])
        )

    # For a<=b<=c<=d, C(a,c)+C(b,d)<=C(a,d)+C(b,c) holds separately for
    # each t (min of the left and right distances). Thus optimal predecessor
    # indices are monotone. Bisecting columns avoids a T x T distance matrix.
    width = t - k + 1
    parents = np.empty((k - 3, width), dtype=np.int32)
    prev = edge(0, np.arange(1, width + 1))
    for level in range(2, k - 1):
        nxt = np.empty(width)
        stack = [(0, width - 1, 0, width - 1)]
        while stack:
            first, last, lo, hi = stack.pop()
            if last - first < 24:
                col = np.arange(first, last + 1)
                row = np.arange(lo, min(hi, last) + 1)[:, None]
                trial = prev[row] + edge(level - 1 + row, level + col)
                trial[row > col] = np.inf
                idx = trial.argmin(axis=0)
                parents[level - 2, col] = lo + idx
                nxt[col] = trial[idx, col - first]
            else:
                mid = (first + last) // 2
                row = np.arange(lo, min(hi, mid) + 1)
                trial = prev[row] + edge(level - 1 + row, level + mid)
                best = int(trial.argmin())
                parents[level - 2, mid] = lo + best
                nxt[mid] = trial[best]
                stack.extend([(first, mid - 1, lo, lo + best), (mid + 1, last, lo + best, hi)])
        prev = nxt

    last = prev + edge(k - 2 + np.arange(width), t - 1)
    col = int(last.argmin())
    path = [t - 1, col + k - 2]
    for level in range(k - 2, 1, -1):
        col = int(parents[level - 2, col])
        path.append(col + level - 1)
    return [0, *reversed(path)]


def select_frames(arms, n, *, settings=_DEFAULT_MOTION, frame_count=None):
    """Select from all synchronized samples, including both endpoints."""
    info = importance(arms, settings, frame_count=frame_count)
    return select_weighted(info["weights"], n)


def checked_indices(indices, count, name):
    ids = list(indices)
    if (
        not ids
        or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in ids)
        or ids[0] < 0
        or ids[-1] >= count
        or any(a >= b for a, b in pairwise(ids))
    ):
        raise ValueError(f"{name} must contain increasing integers within [0, {count - 1}]")
    return [int(i) for i in ids]


def sample_context(
    context: Context, frame_count: int, *, fps: float, trajectory: Trajectory | None = None
) -> list[int]:
    """Select source-frame IDs without loading RGB pixels or an inference backend.

    trajectory maps arm names to (pose[T,7], hand[T] or hand[T,D]). Use
    metres, unit quaternions and hand values calibrated to [0,1]. Each
    row must correspond to the same source frame, before target filtering.
    """
    if (
        isinstance(frame_count, (bool, np.bool_))
        or not isinstance(frame_count, (int, np.integer))
        or frame_count < 1
    ):
        raise ValueError("Expected a positive video frame count")
    if context.sampling == "uniform":
        return (
            np.linspace(0, frame_count - 1, min(context.num_frames, frame_count))
            .round()
            .astype(int)
            .tolist()
        )
    if context.sampling != "three_signal":
        raise ValueError(f"Unknown context sampling method: {context.sampling}")
    if trajectory is None:
        raise ValueError(
            "teacher.context.sampling='three_signal' requires trajectory={arm: (pose, hand)}. "
            "Use 'uniform' for video-only input."
        )
    if fps is None or isinstance(fps, bool) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Three-signal sampling requires a positive, finite fps")
    return select_frames(
        trajectory,
        context.num_frames,
        settings=MotionSettings(fps=float(fps)),
        frame_count=frame_count,
    )
