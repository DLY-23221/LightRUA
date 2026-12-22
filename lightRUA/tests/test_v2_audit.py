import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import adapters
from dataset import export, summarize
from live import Live, Run
from local_vision import Retriever


class Audit(unittest.TestCase):
    def test_sequence_includes_in_between_inputs_no_foreign_or_tracking_frames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = Live(root / "places.db")
            self.addCleanup(c.close)
            c.active = c.driving = c.authorized = True
            r = c.worker = Run(c)
            for k in [4, 2, 3]:
                r.sample_image(k, adapters.sample(), "vlnce")
            r.sample_image(5, adapters.sample(), "tracking")
            r.record("prediction", stamp=4, prediction=dict(stop=True))
            c.finish("done")
            d = root / "out"
            report = export(root, r.trail.id, d)
            self.assertEqual(report["sequence_frames"], 3)
            seq = [
                json.loads(row)
                for row in (d / "sequence.jsonl").read_text().splitlines()
            ]
            self.assertEqual([e["stamp"] for e in seq], [2, 3, 4])
            self.assertEqual(seq[-1]["file"], "observation-1.jpg")
            self.assertTrue(all((d / e["file"]).is_file() for e in seq))

    def test_benchmark_fails_closed_for_missing_route_lengths(self):
        base = dict(
            run="a",
            site="l",
            task="return_multi",
            setting="same",
            reported_completed=True,
            finished=True,
            outcome="failed",
            interventions=0,
            odom_m=13,
            reference_m=11,
            missing_trials=[],
            unlinked_requests=0,
            foreground_api_ms=1000,
        )
        s = summarize(
            [
                base,
                dict(base, run="b", missing_trials=["x"]),
                dict(base, run="c", reference_m=None),
            ]
        )[0]
        self.assertEqual(s["excess_median_m"], 2)
        self.assertEqual(s["comparable_routes"], 1)
        self.assertEqual(s["false_completion_rate"], 1)
        self.assertIsNone(s["passed"])

    def test_warm_gallery_larger_than_old_cache(self):
        r = Retriever(None)
        photos = [(i, str(i).encode()) for i in range(270)]
        with patch.object(r, "embed", return_value=np.ones(1)) as encode:
            r.rank(b"query", photos)
            encode.reset_mock()
            r.rank(b"next", photos)
            self.assertEqual(encode.call_count, 1)

    def test_raw_imu_preserved(self):
        from odometry import sensor_fields

        m = SimpleNamespace(
            quaternion=[1.0, 0.0, 0.0, 0.0],
            gyroscope=[0.0, 0.0, -0.2],
            accelerometer=[0.0, 0.0, 9.8],
        )
        self.assertEqual(sensor_fields(m)["gyroscope"][2], -0.2)
        m.accelerometer[2] = float("nan")
        self.assertNotIn("accelerometer", sensor_fields(m))

    def test_cannot_continue_training_on_prior_training_group_as_test(self):
        from learning import train
        from simulator import demonstrations

        cases = list(demonstrations(90))
        model = train(cases)["model"]
        with self.assertRaises(ValueError):
            train([c for c in cases if c["site"] != "sim-4"], model)
