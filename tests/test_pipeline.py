"""Exercise actual decoding, persistence, recovery, and rendering without GPU weights."""

import errno
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import av
import numpy as np
from PIL import Image

from egogap.config import Config, load_config
from egogap.teacher.checkpoints import assemble, complete
from egogap.teacher.pipeline import execute, summarize
from egogap.teacher.scoring import ANSWERS, score_letter_probs
from egogap.teacher.session import initialize, verify_resume
from egogap.teacher.worker import run_worker
from egogap.visualization.report import export
from egogap.visualization.video import mp4
from egogap.writer import frame_dir, locked, read_json, write_json


class FakeTeacher:
    def __init__(self, cfg):
        self.cfg = cfg
        self.letter_ids = {k: i for i, k in enumerate(ANSWERS)}

    def prepare(self, context, messages):
        self.prompt = str(messages)

    def predict(self, images):
        answers = []
        for k in range(len(images)):
            lp = dict.fromkeys(ANSWERS, math.log(0.5)) if k else {}
            r = score_letter_probs(lp, self.cfg.teacher.scoring)
            answers.append({**r, "num_cached_tokens": 8, "prompt_tokens": 10, "retries": 0})
        return answers


class TestPipeline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.src = self.root / "demo.mp4"
        with mp4(self.src, (320, 180), 20) as encode:
            for i in range(5):
                encode(Image.new("RGB", (320, 180), (i * 48, 20, 10)))
        write_json(self.root / "preprocessor_config.json", {"patch_size": 16, "merge_size": 2})
        write_json(
            self.root / "config.json",
            {"vision_config": {"patch_size": 16, "spatial_merge_size": 2}},
        )
        self.cfg = load_config(
            overrides={
                "teacher": {
                    "model": str(self.root),
                    "gpu": "0",
                    "context": {"num_frames": 2},
                    "annotation": {"stride": 2},
                }
            }
        )
        with patch("egogap.teacher.session.environment", return_value={}):
            self.meta = initialize(self.run, self.cfg, self.src, "Place a cube. </script>")
        self.fp = self.meta["fingerprint"]

    def annotate(self, ids):
        write_json(self.run / "jobs.json", [{"gpu": "0", "indices": ids}])
        run_worker(self.run, 0, FakeTeacher)

    def test_resume_and_integrity(self):
        self.annotate([2])
        self.assertTrue(complete(self.run, 2, self.fp, (9, 16)))
        self.assertFalse(complete(self.run, 0, self.fp, (9, 16)))
        self.assertFalse(complete(self.run, 2, "other", (9, 16)))
        self.cfg.teacher.gpu = "2"
        self.assertEqual(verify_resume(self.run, self.cfg)["indices"], [0, 2, 4])
        self.cfg.teacher.annotation.stride = 1
        with self.assertRaises(ValueError):
            verify_resume(self.run, self.cfg)
        self.cfg.teacher.annotation.stride = 2
        directory = frame_dir(self.run, 2)
        (directory / "cells.jsonl").write_text("damaged")
        self.assertFalse(complete(self.run, 2, self.fp, (9, 16)))
        self.annotate([2])
        self.assertTrue(complete(self.run, 2, self.fp, (9, 16)))
        self.assertEqual(len(list(directory.parent.glob(".000002.invalid-*"))), 1)
        self.src.write_bytes(b"video changed")
        with self.assertRaises(ValueError):
            verify_resume(self.run, self.cfg)

    def test_snapshot_is_independent_of_defaults(self):
        self.cfg.teacher.gpu = "1,2"
        self.cfg.teacher.context.num_frames = 9
        saved = Config.from_run(self.run)
        self.assertEqual(saved.teacher.context.num_frames, 2)
        self.assertEqual(saved.teacher.gpu, "0")
        self.assertEqual(saved.teacher.grid.box.width, 2)
        self.assertEqual(saved.teacher.inference.batch_size, 144)
        self.assertEqual(saved.teacher.gpu_memory_utilization, 0.8)
        self.assertEqual(saved.teacher.model_path, self.root)
        self.assertEqual(verify_resume(self.run, saved), self.meta)

    def test_run_lock(self):
        with locked(self.run), self.assertRaises(RuntimeError), locked(self.run):
            self.fail("duplicate writer")

    def test_sparse_merge_and_exports(self):
        self.annotate([0, 4])
        with self.assertRaises(OSError):
            assemble(self.run, [0, 2, 4], self.cfg, self.fp)
        self.annotate([2])
        stats = assemble(self.run, [0, 2, 4], self.cfg, self.fp)
        summary = summarize(stats)
        self.assertEqual((summary["valid"], summary["invalid"]), (429, 3))
        folder = self.run / "labels"
        self.assertEqual(np.load(folder / "frame_indices.npy").tolist(), [0, 2, 4])
        np.testing.assert_allclose(np.load(folder / "timestamps.npy"), [0, 0.1, 0.2])
        scores = np.load(folder / "relevance.npy")
        mask = np.load(folder / "valid_mask.npy")
        self.assertEqual(scores.shape, (3, 9, 16))
        self.assertTrue(np.isnan(scores[:, 0, 0]).all())
        self.assertTrue(np.all(scores[mask] == 0.5))
        export(self.run, self.meta, self.cfg, stats, summary)
        out = self.run / "visualization"
        html = (out / "report.html").read_text()
        self.assertNotIn("Place a cube. </script>", html)
        blob = html.split('id="egodata" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(len(json.loads(blob)["frames"]), 3)
        for name in ("comparison.mp4", "overlay.mp4"):
            with av.open(str(out / name)) as video:
                self.assertEqual(len(list(video.decode(video=0))), 3)
        state = read_json(self.run / "worker-0.json")
        self.assertEqual(state["phase"], "done")

    def test_frozen_prompts_and_context(self):
        self.assertEqual(self.meta["sampling"]["frames_indices"], [0, 4])
        p = self.run / "messages.json"
        write_json(p, [])
        with self.assertRaises(ValueError):
            verify_resume(self.run, self.cfg)

    def test_transient_stale_handle(self):
        with patch.object(
            Path, "read_text", side_effect=[OSError(errno.ESTALE, "stale"), '{"ok":1}']
        ):
            self.assertEqual(read_json(self.root / "progress.json"), {"ok": 1})

    def test_resume_shards_only_pending_frames(self):
        self.annotate([2])
        self.cfg.teacher.gpu = "0,1,2,3"

        def start(run, shard, gpu, status_dir, lock):
            run_worker(run, shard, FakeTeacher, status_dir=status_dir)
            return Mock(poll=Mock(return_value=None))

        with (
            patch("egogap.teacher.parallel.WorkerPool.submit", side_effect=start),
            patch("egogap.teacher.parallel.gpu_memory", return_value={}),
        ):
            execute(self.run, self.cfg)
        jobs = read_json(self.run / "jobs.json")
        self.assertEqual([(j["gpu"], j["indices"]) for j in jobs], [("0", [0]), ("1", [4])])
        self.assertEqual(read_json(self.run / "summary.json")["processed_this_run"], 2)
        self.assertEqual(read_json(self.run / "progress.json")["phase"], "complete")
        np.testing.assert_array_equal(np.load(self.run / "labels/frame_indices.npy"), [0, 2, 4])
