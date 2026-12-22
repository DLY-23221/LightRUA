import unittest

import cv2
import numpy as np

from course import LocalCourse
import instance
from route_memory import GoalEstimate
from trail import Pose
from turns import compile_turns


def forward():
    return dict(
        stop=False,
        speed=[0.45, 0.0, 0.0],
        waypoints=[[0.15 * i, 0, 0] for i in range(1, 11)],
    )


class MovingAim(unittest.TestCase):
    def test_both_sides_with_latency_compensation_and_no_hold(self):
        for side in (1, -1):
            row = dict(x=0, y=0, yaw=side * 0.05, t=1.3)
            co = LocalCourse()
            p = dict(forward(), target_yaw=side * 0.2)
            v, y, w = co.command(p, row)
            self.assertEqual((v, y), (0.45, 0))
            self.assertGreater(side * w, 0.06)
            self.assertLess(
                abs(co.command(p, dict(row, x=0.06, yaw=side * 0.20))[2]), 0.01
            )
            self.assertEqual(co.command(forward(), row), [0.45, 0, 0])
            for speed in ([0, 0.2, 0], [0, 0, -0.8], [-0.15, 0, 0]):
                path = [[v * i / 3 for v in speed] for i in range(1, 11)]
                self.assertEqual(
                    co.command(dict(p, speed=speed, waypoints=path), row), speed
                )
            self.assertEqual(co.command(dict(p, stop=True), row), [0, 0, 0])

    def test_steer_into_delayed_arc_before_pivot_tail(self):
        for side in (1, -1):
            p = forward()
            for i in range(1, 10):
                p["waypoints"][i][1] = side * 0.008 * i * i
                p["waypoints"][i][2] = side * 0.057 * i
            p["waypoints"][-1] = [1.3, side * 0.6, side * 1.1]
            co = LocalCourse()
            v, y, w = co.command(p, dict(x=0, y=0, yaw=0))
            self.assertGreater(side * w, 0.06)
            self.assertEqual(v, 0.45)
            self.assertTrue(co.refresh)

    def test_near_map_disagreement_after_stop(self):
        g = GoalEstimate()
        ctx = (0, 3, "地标")
        g.observe(ctx, dict(xy=[3.52, 2.35], inliers=3))
        pose = Pose(3.43, 1.86, 0.38)
        obs = dict(
            action="navigate",
            proximity="distant",
            target_x=590,
            base_y=0,
            target_visible=True,
        )
        self.assertTrue(g.disagrees(ctx, pose, obs))
        self.assertFalse(g.disagrees(ctx, pose, dict(obs, proximity="near")))
        self.assertFalse(g.disagrees(ctx, Pose(0, 0, 0.38), obs))
        self.assertFalse(g.disagrees((0, 4, "地标"), pose, obs))

    def test_box_tracks_on_gray_then_discards_lost(self):
        rng = np.random.default_rng(3)
        patch = rng.integers(15, 230, (40, 24), np.uint8)

        def frame(i):
            im = np.full((216, 384), 127, np.uint8)
            if i is not None:
                im[64:104, 180 + i : 204 + i] = patch
            return cv2.imencode(".jpg", im)[1].tobytes()

        t = instance.BoxFlow(frame(0), (180, 64, 24, 40))
        for i in range(1, 5):
            self.assertAlmostEqual(
                t.update(0.35 * i, frame(-5 * i)), 192 - 5 * i, delta=2
            )
        self.assertIsNone(t.update(1.7, frame(None)))
        self.assertIsNone(t.update(2.0, frame(-20)))
        t = instance.BoxFlow(frame(0), (180, 64, 24, 40))
        t.update(0.1, frame(0))
        self.assertIsNone(t.update(2, frame(0)))

    def test_revisit_preserves_final_heading(self):
        steps = [
            dict(kind=k, goal=g)
            for k, g in [
                ("go", "去柜台"),
                ("return", "直接返回起点"),
                ("revisit", "去柜台"),
                ("return", "直接返回起点并以初始朝向停下"),
            ]
        ]
        p = compile_turns(
            "去柜台，然后直接返回起点，再去柜台，然后直接返回起点并以初始朝向停下",
            steps,
        )
        self.assertEqual(
            [s["kind"] for s in p], ["go", "return", "revisit", "return", "face"]
        )
        self.assertTrue(p[-1]["initial"])


class LiveAim(unittest.TestCase):
    def setUp(self):
        import test_leg_context

        self.session = test_leg_context.SessionTests()
        self.session.setUp()
        self.addCleanup(self.session.doCleanups)
        self.r = r = self.session.r
        r.trail.bind(r.c.feedback.track.generation)
        r.hint_pose = Pose(1, 0, 0)
        self.obs = dict(
            target_visible=True,
            target_consistent=True,
            base_y=510,
            target_x=580,
            action="navigate",
            proximity="distant",
            instruction="Walk to the open space in front of the stand and stop.",
        )

    def test_normal_approach_emits_forward_and_turn_together(self):
        from test_parked_goal import picture

        r = self.r
        self.session.pic = r.reference = picture(10, 223)
        r.prepare_approach(self.obs)
        self.assertIsNotNone(r.growth)
        r.segment("vlnce", self.obs["instruction"])
        speed, stamp = self.session.cmd.call_args.args
        self.assertGreater(speed[0], 0)
        self.assertLess(speed[2], -0.04)
        r.close_continuation()
        r.prepare_approach(
            dict(self.obs, instruction="Walk through the doorway and stop.")
        )
        self.assertIsNone(r.growth)
        self.assertIsNone(r.aim_pixel)

    def test_near_map_conflict_sends_observation_not_a_fresh_go(self):
        from unittest.mock import patch

        r = self.r
        r.sent = True
        r.stops = 1
        r.goal_estimate.observe(
            (0, r.trail.generation, r.j.current["goal"]), dict(xy=[1, 0.85], inliers=3)
        )
        with (
            patch.object(r, "observe", return_value=(self.obs, 1, self.session.pic)),
            patch.object(r, "look_from_memory", return_value=False) as look,
            patch.object(r, "segment") as segment,
        ):
            self.assertIn("未切换", r.execute())
        look.assert_called_once()
        segment.assert_not_called()
        self.assertFalse(r.j.done)

    def test_first_leg_prepared_only_after_authorization(self):
        from test_parked_goal import picture
        from unittest.mock import patch

        r = self.r
        self.session.pic = r.reference = picture(10, 223)
        r.c.authorized = False
        r.trail.generation = None
        r.prepare_approach(self.obs)
        self.assertIsNone(r.growth)
        self.session.cmd.assert_not_called()
        with patch.object(
            r,
            "wait_authorization",
            side_effect=lambda: setattr(r.c, "authorized", True),
        ):
            r.segment("vlnce", self.obs["instruction"])
        speed, stamp = self.session.cmd.call_args.args
        self.assertLess(speed[2], -0.04)
        r.close_continuation()
