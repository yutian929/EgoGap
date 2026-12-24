import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from egogap.config import load_config
from egogap.teacher import HindsightTeacher
from egogap.teacher.scoring import ANSWERS, extract, score_letter_probs


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.probs = {"No": math.log(0.5), "Yes": math.log(0.5)}

    def test_binary_softmax_and_entropy(self):
        self.assertEqual(ANSWERS, ("No", "Yes"))
        v = score_letter_probs(self.probs, self.cfg.teacher.scoring)
        self.assertTrue(v["valid"])
        self.assertAlmostEqual(v["score"], 0.5)
        self.assertAlmostEqual(v["entropy"], math.log(2))
        skewed = {"No": math.log(0.04), "Yes": math.log(0.96)}
        self.assertAlmostEqual(score_letter_probs(skewed, self.cfg.teacher.scoring)["score"], 0.96)

    def test_binary_protocol_and_probability_mass(self):
        for name, value in (("levels", list("ABCDE")), ("weights", [0.2, 0.8])):
            with self.assertRaisesRegex(ValueError, "extra_forbidden"):
                load_config({"teacher": {"scoring": {name: value}}})
        cfg = self.cfg.teacher.scoring
        result = score_letter_probs({"No": math.log(0.192), "Yes": math.log(0.768)}, cfg)
        self.assertAlmostEqual(result["score"], 0.8)
        self.assertEqual(result["score"], result["probs"]["Yes"])
        result = score_letter_probs({"No": math.log(0.01), "Yes": math.log(0.89)}, cfg)
        self.assertEqual(result["error"], "low_probability_mass")
        self.assertIsNone(result["score"])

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
        self.assertNotIn("raw_logprobs", record)
        self.cfg.output.save_raw_logprobs = True
        self.assertEqual(extract(o, ids, self.cfg)["raw_logprobs"], self.probs)

    def test_default_whole_frame_and_explicit_smaller_batch(self):
        teacher = HindsightTeacher.__new__(HindsightTeacher)
        teacher.cfg, teacher.sampling = self.cfg, "first"
        teacher._generate = Mock(side_effect=lambda images, _: [{"valid": True} for _ in images])
        teacher.predict(list(range(192)))
        teacher._generate.assert_called_once()
        self.cfg.teacher.inference.batch_size = 144
        teacher._generate.reset_mock()
        teacher.predict(list(range(192)))
        self.assertEqual(
            [len(call.args[0]) for call in teacher._generate.call_args_list], [144, 48]
        )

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
