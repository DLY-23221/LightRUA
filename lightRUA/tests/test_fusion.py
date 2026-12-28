import math
import unittest
from unittest.mock import patch

from trail import Guide, Mark, Pose


class FusionTests(unittest.TestCase):
    def test_cancelled_run_closes_vision_worker(self):
        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        r = Run(c)
        with (
            patch.object(r, "execute", side_effect=InterruptedError),
            patch.object(r.route_vision, "close") as close,
        ):
            r.run()
            close.assert_called_once()

    def setUp(self):
        self.g = Guide(
            [
                Mark(4, Pose(0, 0, 0), 4),
                Mark(3, Pose(1, 0, 0), None),
                Mark(2, Pose(2, 0, 0), None),
                Mark(1, Pose(3, 0, 0), 1),
            ]
        )
        self.p = Pose(0, 0, 0)
        self.h = self.g.hint(self.p)

    def test_support_only_current_target_no_jump(self):
        from fusion import fuse

        self.assertEqual(self.h["frame"], 2)
        result = fuse(
            self.g, self.p, self.h, [(1, 0.97)], [(1, 0.98, 0.2), (2, 0.85, 0.48)]
        )
        self.assertEqual(result["side"], "中")
        self.assertEqual(result["frame"], 2)
        self.assertEqual(result["place"], 1)
        self.assertFalse(self.h["near"])
        self.assertEqual(self.g.target, 2)
        self.assertNotIn("side", fuse(self.g, self.p, self.h, [], [(1, 0.99, 0.51)]))

    def test_ignore_behind_weak_or_disagreeing_projection(self):
        from fusion import fuse

        for yaw, x, score in [
            (math.pi, 0.5, 0.99),
            (0.44, 0.23, 0.99),
            (0, 0.5, 0.1),
            (0, 1.2, 0.99),
            (0, 0.5, float("nan")),
        ]:
            out = fuse(self.g, Pose(0, 0, yaw), self.h, [], [(2, score, x)])
            self.assertNotIn("side", out)
        out = fuse(self.g, Pose(0, 0, 0.44), self.h, [], [(2, 0.92, 0.76)])
        self.assertEqual(out["side"], "右")

    def test_near_never_steers_even_with_match(self):
        from fusion import fuse

        p = Pose(3.57, 0, 0)
        h = self.g.hint(p)
        self.assertTrue(h["near"])
        result = fuse(self.g, p, h, [(1, 0.9)], [(1, 0.99, 0.33)])
        self.assertNotIn("side", result)
        self.assertIn("冲突", result["status"])
        self.assertNotIn("arrived", result)

    def test_bad_worker_does_not_prevent_observation(self):
        from fusion import RouteVision

        vision = RouteVision()
        self.addCleanup(vision.close)
        with patch.object(vision, "query", side_effect=TimeoutError) as query:
            for _ in range(2):
                data = vision.observe(
                    self.g, self.p, self.h, [], [(1, b"image")], b"eye"
                )
                self.assertIn("回退", data["status"])
            query.assert_called_once()

    def test_stopped_observation_passes_evidence_without_changing_arrival(self):
        import time

        import adapters
        from live import Live, Run
        from planner import Journey

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        image = adapters.sample()
        goal = c.db.save(c.site, "起点", image)
        r.j = Journey([{"kind": "return", "goal": "起点"}], goal)
        r.here = goal
        r.trail.capture(c.db, c.site, Pose(2, 0, 0), image, "start", goal)
        r.trail.capture(c.db, c.site, Pose(0, 0, 0), image)
        stamp = time.monotonic()
        c.feedback.track.rows.append(dict(t=stamp, x=0, y=0, yaw=0))
        result = dict(status="方向一致", side="中", frame=r.trail.points[0].id)
        with (
            patch.object(r, "frame", return_value=(stamp, image)),
            patch.object(r.route_vision, "observe", return_value=result),
            patch.object(
                r,
                "ask",
                return_value=dict(match=0, scene="a", instruction="Go", evidence="a"),
            ) as ask,
        ):
            r.observe(goal)
            self.assertEqual(ask.call_args.args[1]["route"]["fusion"], result)
            self.assertEqual(r.telemetry.guidance["fusion"], result)
            self.assertFalse(r.j.done)
            self.assertIsNone(c.motor)
