import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from egogap.config import load_config
from egogap.scoring import extract, score_letter_probs
from egogap.teacher import HindsightTeacher


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.probs = dict.fromkeys("ABCDE", math.log(0.2))

    def test_conditional_mean_and_entropy(self):
        v = score_letter_probs(self.probs, self.cfg.scoring)
        self.assertTrue(v["valid"])
        self.assertAlmostEqual(v["score"], 0.5)
        self.assertAlmostEqual(v["entropy"], math.log(5))
        skewed = dict.fromkeys("ABCDE", math.log(0.02))
        skewed["E"] = math.log(0.92)
        self.assertAlmostEqual(score_letter_probs(skewed, self.cfg.scoring)["score"], 0.95)

    def test_invalid_does_not_create_neutral_target(self):
        cases = [{}, {"A": -1}, dict.fromkeys("ABCDE", -3), {**self.probs, "B": float("-inf")}]
        for case in cases:
            v = score_letter_probs(case, self.cfg.scoring)
            self.assertIsNone(v["score"])
            self.assertFalse(v["valid"])

    def test_token_mapping(self):
        ids = dict(zip("ABCDE", range(5), strict=True))
        seq = SimpleNamespace(
            text="A", logprobs=[{i: SimpleNamespace(logprob=math.log(0.2)) for i in range(5)}]
        )
        o = SimpleNamespace(outputs=[seq], prompt_token_ids=[1, 2, 3], num_cached_tokens=2)
        record = extract(o, ids, self.cfg)
        self.assertEqual(record["prompt_tokens"], 3)
        self.assertEqual(record["num_cached_tokens"], 2)
        self.assertEqual(record["raw_logprobs"], self.probs)

    def test_retry_only_bad_cells_without_reordering(self):
        teacher = HindsightTeacher.__new__(HindsightTeacher)
        teacher.cfg = self.cfg
        teacher.sampling, teacher.retry = "top20", "exact"
        teacher._generate = Mock(
            side_effect=[
                [{"valid": False}, {"valid": True, "score": 0.9}],
                [{"valid": True, "score": 0.6}],
            ]
        )
        result = teacher.predict(["a", "b"])
        teacher._generate.assert_called_with(["a"], "exact")
        self.assertEqual([r["score"] for r in result], [0.6, 0.9])
        self.assertEqual([r["retries"] for r in result], [1, 0])
