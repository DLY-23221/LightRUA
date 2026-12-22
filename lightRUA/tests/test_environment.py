import unittest

import numpy as np

from environment import calibrate, fuse


class EnvironmentTest(unittest.TestCase):
    def test_resistant_to_wrong_correspondences(self):
        x = np.linspace(1, 6, 100)
        inverse = 0.2 * x + 0.1
        inverse[::8] = 0.1
        self.assertTrue(np.allclose(calibrate(x, inverse), [0.2, 0.1], atol=0.012))
        self.assertIsNone(calibrate(x, 7 - x))
        self.assertIsNone(calibrate(x, np.ones_like(x)))
        self.assertIsNone(calibrate(x[:4], inverse[:4]))

    def test_multiple_samples_in_one_frame_do_not_count_as_more_views(self):
        xyz = np.array([[0, 0, 0], [0.001, 0, 0], [1, 1, 1]], np.float32)
        rgb = np.array([[50, 60, 70], [50, 60, 70], [255, 0, 0]])
        points, colors = fuse([(xyz, rgb), (xyz[:1], rgb[:1])])
        self.assertEqual(len(points), 1)
        self.assertLess(np.linalg.norm(points[0]), 0.01)
        self.assertEqual(colors.tolist(), [[50, 60, 70]])


class ContinuousRouteTest(unittest.TestCase):
    def test_roll_only_at_unnamed_forward_samples(self):
        import math

        from trail import Guide, Mark, Pose

        p = Pose(0.62, 0, 0)
        for name, end, yaw, allowed in [
            (None, (2, 0), 0, True),
            (3, (2, 0), 0, False),
            (None, (1, 1), 0, False),
            (None, (2, 0), math.pi, False),
        ]:
            g = Guide(
                [
                    Mark(1, Pose(0, 0, 0), 1),
                    Mark(2, Pose(1, 0, 0), name),
                    Mark(3, Pose(*end, 0), None),
                    Mark(4, Pose(3, 1, 0), 2),
                ]
            )
            here = Pose(p.x, p.y, yaw)
            self.assertTrue(g.reached(here))
            self.assertEqual(g.continue_edge(here, 1), allowed)
            self.assertEqual(g.target, 2 if allowed else 1)
            if allowed:
                self.assertFalse(g.reached(here))

    def test_goal_has_priority_over_rolling(self):
        from trail import Guide, Mark, Pose

        g = Guide([Mark(i, Pose(i * 0.6, 0, 0), None) for i in range(3)])
        here = Pose(0.56, 0, 0)
        self.assertTrue(g.reached(here))
        self.assertFalse(g.continue_edge(here, 1))


class ComponentTest(unittest.TestCase):
    def test_upright_straight_component_needs_heading_and_motion(self):
        from mapping import fit_oriented

        src = np.array([[x, 0.0, 0.0] for x in range(10)])
        dst = src * 0.4 + [1.0, 2.0, 0.0]
        axes = np.tile([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]], (10, 1, 1))
        yaw = np.zeros(10)
        sim = fit_oriented(src, dst, axes, yaw)
        np.testing.assert_allclose(sim * src[4], dst[4], atol=1e-6)
        self.assertIsNone(fit_oriented(src, dst, axes, yaw + np.pi))
        self.assertIsNone(fit_oriented(src, dst * 0.1, axes, yaw))
        self.assertIsNone(fit_oriented(src * 0, dst, axes, yaw))
        self.assertIsNone(fit_oriented(src, dst, axes, yaw + np.nan))

    def test_conflicting_localizations_are_not_averaged(self):
        from relocalize import consistent_fix

        a = dict(x=0, y=0, yaw=3.14, inliers=18)
        b = dict(x=0.1, y=0, yaw=-3.14, inliers=30)
        self.assertEqual(consistent_fix([a, b]), b)
        self.assertIsNone(consistent_fix([a, dict(b, x=1)]))
        self.assertIsNone(consistent_fix([a, dict(b, yaw=1)]))

    def test_dense_map_survives_degraded_rebuild(self):
        from io import BytesIO

        from planner import Places
        from trail import Pose

        store = Places(":memory:")
        self.addCleanup(store.close)
        store.add_frame("A", "r", Pose(0, 0, 0), "sample", None, None)
        blob = BytesIO()
        np.savez(blob, xyz=np.ones((1, 3)))
        store.spatial.save_model(
            "A", "r", dict(environment=dict(vertices=820)), blob.getvalue(), b"dense"
        )
        with self.assertRaisesRegex(ValueError, "保留原环境图"):
            store.spatial.save_model("A", "r", {}, blob.getvalue(), b"sparse")
        self.assertEqual(
            store.db.execute("select ply from sfm_maps").fetchone()[0], b"dense"
        )

    def test_route_monitor_honors_fresh_stop(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from live import Live, Run
        from trail import Guide, Mark, Pose

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.authorized = c.driving = True
        r = c.worker = Run(c)
        r.j = SimpleNamespace(current={"kind": "return"})
        r.sent = True
        c.feedback.track.rows.append(dict(x=0.61, y=0, yaw=0))
        with (
            patch.object(r, "brake") as brake,
            patch.object(r, "record") as record,
            patch.object(r, "mark"),
        ):
            for stop in (False, True):
                g = r.watch_guide = r.trail.active = Guide(
                    [Mark(i, Pose(i, 0, 0), None) for i in range(4)]
                )
                self.assertEqual(r.check_route(model_stop=stop), stop)
                self.assertEqual(g.target, 1 if stop else 2)
                self.assertEqual(
                    record.call_args.args[0], "route_stop" if stop else "route_continue"
                )
            brake.assert_called_once()
