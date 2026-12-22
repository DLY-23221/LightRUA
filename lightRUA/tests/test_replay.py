import tempfile
import unittest
from pathlib import Path

import adapters
from planner import Places
from trail import Pose, Trail


class ReplayTest(unittest.TestCase):
    def test_heading_breakdown_counts_coverage_not_predicted_orientation(self):
        import math

        from replay_route import Frame, evaluate

        ref = [Frame(1, Pose(0, 0, 3.13), 1, b""), Frame(2, Pose(2, 0, 0), None, b"")]
        queries = [
            Frame(3, Pose(0.1, 0, -3.13), None, b""),
            Frame(4, Pose(2.1, 0, math.pi), None, b""),
            Frame(5, Pose(1, 4, 0), None, b""),
        ]
        metrics = evaluate(ref, queries, [0, 0, 1])
        self.assertEqual(metrics["by_view"]["aligned"], {"count": 1, "within_1m": 1})
        self.assertEqual(metrics["by_view"]["reverse"], {"count": 1, "within_1m": 0})
        self.assertEqual(metrics["by_view"]["no_nearby_ref"]["count"], 1)
        self.assertEqual(metrics["covered_queries"], 2)
        self.assertEqual(metrics["worst"][0][:2], [5, 2])

    def test_passed_intermediate_triggers_review_not_arrival(self):
        from replay_route import replay
        from trail import Mark

        ref = [
            Mark(1, Pose(0, 0, 0), 1),
            Mark(2, Pose(1, 0, 0), None),
            Mark(3, Pose(3, 0, 0), None),
        ]
        samples = [dict(t=i, x=x, y=0.7, yaw=3) for i, x in enumerate([3, 0.97, 0])]
        result = replay(ref, samples, [dict(t=1.5), dict(t=0.1)])
        self.assertIsNone(result["candidate_s"])
        self.assertEqual(result["brake_s"], 1)
        self.assertEqual(result["brake_frame"], 1)
        self.assertEqual(result["later_requests"], 1)

    def test_offline_split_no_return_frames_leak_into_baseline(self):
        from replay_route import evaluate, load_route

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            db = Places(path)
            t = Trail()
            for i in range(4):
                t.capture(
                    db,
                    "A",
                    Pose(i, 0, 0),
                    adapters.sample(),
                    "start" if i == 0 else "sample",
                    1 if not i else None,
                )
            t.capture(db, "A", Pose(0.26, 0.05, 0), adapters.sample(), "back")
            db.close()
            ref, queries = load_route(path, t.id[:10], 4)
            self.assertEqual([m.id for m in ref], [1, 2, 3, 4])
            self.assertEqual([m.id for m in queries], [5])
            self.assertEqual(evaluate(ref, queries, [0])["within_1m"], 1)
            self.assertEqual(evaluate(ref, queries, [3])["within_1m"], 0)
            with self.assertRaises(ValueError):
                load_route(path, "bad", 4)

    def test_replay_marks_first_candidate_without_declaring_arrival(self):
        from replay_route import replay
        from trail import Mark

        ref = [Mark(i + 1, Pose(i, 0, 0), None if i else 2) for i in range(3)]
        samples = [
            dict(x=x, y=0, yaw=0, t=i * 0.05)
            for i, x in enumerate([-1.3, -0.98, -0.76, -0.33, -0.2, 2])
        ]
        result = replay(ref, samples)
        self.assertEqual(result["candidate_s"], 0.1)
        self.assertAlmostEqual(result["closest_m"], 0.2)
        self.assertIsNone(replay(ref, samples[:2])["candidate_s"])
