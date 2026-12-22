import itertools
import unittest

import numpy as np

import egogap
from egogap.sampling import (
    ModalCost,
    MotionSettings,
    importance,
    motion_signals,
    pelt,
    select_frames,
    select_weighted,
)


def still(n):
    return np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 1)), np.ones(n)


def objective(w, selected):
    w = w / w.sum() + 1e-6 / len(w)
    d = np.abs(np.arange(len(w))[:, None] - selected)
    return np.dot(w, d.min(axis=1))


class TestFixedBudget(unittest.TestCase):
    def test_exact_pelt_objective(self):
        # Compare pruning against an independent exhaustive dynamic program.
        rng = np.random.default_rng(9)
        for n, length, penalty in itertools.product([6, 13, 37], [1, 3, 6], [0.0, 2.0, 4.5]):
            x = rng.integers(-1, 2, size=(n, 6))

            def direct(i, j, symbols=x):
                return sum(len(v) - np.bincount(v + 1).max() for v in symbols[i:j].T)

            optimum = {0: -penalty}
            for j in range(length, n + 1):
                optimum[j] = min(
                    v + direct(i, j) + penalty for i, v in optimum.items() if j - i >= length
                )
            ends = [0, *pelt(ModalCost(x), penalty, length), n]
            self.assertGreaterEqual(np.diff(ends).min(), length)
            score = sum(direct(i, j) for i, j in itertools.pairwise(ends)) + penalty * (
                len(ends) - 2
            )
            self.assertEqual(score, optimum[n])

    def test_matches_exhaustive_search(self):
        rng = np.random.default_rng(72)
        for t in (4, 7, 10, 33):
            for k in (2, 3, 4, t - 1, t):
                for w in (rng.random(t), np.eye(1, t, t // 3)[0]):
                    best = min(
                        objective(w, [0, *s, t - 1])
                        for s in itertools.combinations(range(1, t - 1), k - 2)
                    )
                    seq = select_weighted(w, k)
                    self.assertEqual(len(seq), k)
                    self.assertEqual(seq, sorted(set(seq)))
                    self.assertEqual([seq[0], seq[-1]], [0, t - 1])
                    self.assertAlmostEqual(objective(w, seq), best, places=10)

    def test_large_matches_dense_dp(self):
        rng = np.random.default_rng(100)
        n = 144
        for weights in [rng.random(n), rng.integers(0, 4, n)]:
            w = weights / weights.sum() + 1e-6 / n
            x = np.arange(n)
            cost = np.full((n, n), np.inf)
            for i in range(n):
                gap = np.maximum(0, np.minimum(x - i, x[:, None] - x))
                cost[i, i + 1 :] = (gap * w).sum(axis=1)[i + 1 :]
            dp = cost[0]
            for k in range(3, 18):
                dp = (dp[:, None] + cost).min(axis=0)
                self.assertAlmostEqual(
                    objective(weights, select_weighted(weights, k)), dp[-1], places=10
                )

    def test_short_static_and_invalid(self):
        for n in (1, 2, 5, 34):
            p, h = still(n)
            p[::2, 3:] *= -1.0
            for k in (2, 3, 8, 16, 51):
                cfg = egogap.load_config(
                    {"teacher": {"context": {"sampling": "three_signal", "num_frames": k}}}
                )
                picked = egogap.sample_context(
                    cfg.teacher.context, n, fps=30, trajectory={"arm": (p, h)}
                )
                self.assertEqual(
                    picked, np.linspace(0, n - 1, min(n, k)).round().astype(int).tolist()
                )
        for k in (0, 1, 4.5, True):
            with self.assertRaises(ValueError):
                select_weighted([0, 1, 2], k)
        for w in ([], [1.0, -1.0], [1.0, np.nan]):
            with self.assertRaises(ValueError):
                select_weighted(w, 3)
        for arms in ({}, {"a": still(3), "b": still(4)}, {"a": (p, h * 2)}):
            with self.assertRaises(ValueError):
                importance(arms)
        with self.assertRaises(ValueError):
            importance({"test": still(12)}, MotionSettings(fps=float("nan")))

    def test_each_signal_on_its_own(self):
        t = np.arange(100)
        move = (t - 18).clip(0, 12) / 12
        for c in range(4):
            p, h = still(len(t))
            if c == 0:
                p[:, 0] = 0.1 * move
            elif c == 1:
                half = np.pi / 4 * move
                p[:, 3], p[:, 6] = np.cos(half), np.sin(half)
                p[::2, 3:] *= -1
                self.assertAlmostEqual(motion_signals(p, h)[:, 1].sum(), 90.0, places=5)
            elif c == 2:
                h = 1 - move
            else:
                h = np.column_stack((move, 1 - move, move, 1 - move))
            arms = {"moving": (p, h), "other": still(len(t))}
            seq = select_frames(arms, 3)
            self.assertTrue(19 <= seq[1] <= 30)
            self.assertEqual(importance(arms)["cuts"], [19, 31])
            self.assertEqual(seq, select_frames({"other": (p, h)}, 3))

    def test_joint_count_and_left_right_cancellation(self):
        p, _ = still(120)
        h = (np.arange(120) - 40).clip(0, 16) / 16
        fingers = np.column_stack((h, 1 - h))
        a = importance({"left": (p, fingers)})
        b = importance({"left": (p, np.tile(fingers, (1, 8)))})
        np.testing.assert_allclose(a["weights"], b["weights"])
        both = {"left": (p, h), "right": (p, 1 - h)}
        mirror = {"right": (p, h), "left": (p, 1 - h)}
        self.assertEqual(importance(both)["cuts"], [41, 57])
        self.assertEqual(select_frames(both, 8), select_frames(mirror, 8))
        self.assertTrue(41 <= select_frames(both, 3)[1] <= 56)

    def test_constant_motion_and_small_noise(self):
        p, h = still(50)
        p[:, 0] = np.arange(50) * 0.001
        h[1::2] -= 0.0002
        info = importance({"arm": (p, h)})
        self.assertEqual(info["cuts"], [])
        self.assertGreater(info["components"][:, 0].sum(), 0.99)
        np.testing.assert_equal(info["components"][:, 1:], 0)
        self.assertAlmostEqual(info["weights"].sum(), 1)


if __name__ == "__main__":
    unittest.main()
