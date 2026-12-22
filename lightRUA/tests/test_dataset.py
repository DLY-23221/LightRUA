import json
import tempfile
import unittest
from pathlib import Path

from dataset import export
from planner import Places
from trail import Pose


class DatasetTest(unittest.TestCase):
    def test_scoped_export_and_unknown_labels(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = Places(root / "places.db")
            rid = "a" * 32
            trial = "c" * 32
            db.append_events(
                "s",
                rid,
                [
                    dict(kind="cloud", tool="observe", ms=50),
                    dict(kind="cloud", tool="review", ms=100),
                    dict(kind="request", trial=trial),
                    dict(kind="request", trial="b" * 32),
                    dict(kind="finish", message="通过"),
                ],
            )
            db.add_frame("s", rid, Pose(0, 0, 0), "start", 1, b"one")
            db.add_frame("other", "d" * 32, Pose(1, 0, 0), "start", 1, b"other")
            db.close()
            (root / "trials").mkdir()
            (root / "trials" / (trial + ".json")).write_text(
                json.dumps(
                    dict(id=trial, samples=[dict(t=1, x=0, y=0), dict(t=2, x=0, y=2)])
                )
            )
            dest = root / "out"
            report = export(root, rid[:8], dest)
            self.assertEqual(report["missing_trials"], ["b" * 32])
            self.assertEqual(report["odom_m"], 2)
            self.assertEqual(report["foreground_api_ms"], 50)
            self.assertEqual(report["outcome"], "unknown")
            self.assertEqual([p.read_bytes() for p in dest.rglob("*.jpg")], [b"one"])
            with self.assertRaises(FileExistsError):
                export(root, rid, dest)
            with self.assertRaises(ValueError):
                export(root, "%", None)

    def test_benchmark_does_not_count_takeover_or_unknown_as_success(self):
        from dataset import summarize

        cases = [
            dict(
                run=str(i),
                site="展厅",
                task="return",
                setting="same",
                outcome=status,
                interventions=count,
                finished=True,
                foreground_api_ms=9000,
                odom_m=4,
                missing_trials=[],
                unlinked_requests=0,
            )
            for i, (status, count) in enumerate(
                [
                    ("success", 0),
                    ("success", 1),
                    ("failed", 0),
                    ("unknown", None),
                    ("aborted", None),
                ]
            )
        ]
        (row,) = summarize(cases)
        self.assertEqual((row["success"], row["total"], row["unknown"]), (1, 5, 1))
        self.assertEqual(row["takeovers"], 1)
        self.assertFalse(row["ready"])
        self.assertEqual(
            len(summarize(cases + [dict(cases[0], run="new", setting="novel")])), 2
        )
        with self.assertRaises(ValueError):
            summarize(cases + cases[:1])
