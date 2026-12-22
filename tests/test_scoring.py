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
        self.probs = {"No": math.log(0.5), "Yes": math.log(0.5)}

    def test_binary_softmax_and_entropy(self):
        self.assertEqual(self.cfg.teacher.scoring.levels, ["No", "Yes"])
        self.assertEqual(self.cfg.teacher.scoring.weights, [0.0, 1.0])
        v = score_letter_probs(self.probs, self.cfg.teacher.scoring)
        self.assertTrue(v["valid"])
        self.assertAlmostEqual(v["score"], 0.5)
        self.assertAlmostEqual(v["entropy"], math.log(2))
        skewed = {"No": math.log(0.04), "Yes": math.log(0.96)}
        self.assertAlmostEqual(score_letter_probs(skewed, self.cfg.teacher.scoring)["score"], 0.96)

    def test_custom_five_levels(self):
        cfg5 = load_config(
            overrides={
                "teacher": {
                    "scoring": {"levels": list("ABCDE"), "weights": [0, 0.25, 0.5, 0.75, 1]}
                }
            }
        )
        p5 = dict.fromkeys("ABCDE", math.log(0.2))
        v = score_letter_probs(p5, cfg5.teacher.scoring)
        self.assertTrue(v["valid"])
        self.assertAlmostEqual(v["score"], 0.5)
        self.assertAlmostEqual(v["entropy"], math.log(5))

    def test_invalid_does_not_create_neutral_target(self):
        cases = [{}, {"No": -1}, {"No": -3, "Yes": -3}, {"No": math.log(0.5), "Yes": float("-inf")}]
        for case in cases:
            v = score_letter_probs(case, self.cfg.teacher.scoring)
            self.assertIsNone(v["score"])
            self.assertFalse(v["valid"])

    def test_token_mapping(self):
        ids = {"No": 2753, "Yes": 9454}
        seq = SimpleNamespace(
            text="Yes",
            logprobs=[
                {
                    2753: SimpleNamespace(logprob=math.log(0.5)),
                    9454: SimpleNamespace(logprob=math.log(0.5)),
                }
            ],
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
