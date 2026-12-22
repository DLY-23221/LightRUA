import math
import time
import unittest
from unittest.mock import MagicMock, patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Guide, Mark, Pose


def final_leg():
    # Rounded outbound samples from run a153, reversed after the chair.
    return Guide(
        [
            Mark(68, Pose(-1.29, 0.48, 1.52), 27),
            Mark(67, Pose(-1.32, -0.34, 1.54), None),
            Mark(66, Pose(-1.36, -1.35, 1.55), None),
            Mark(65, Pose(-1.38, -2.24, 1.57), 25),
        ]
    )


class ReturnTests(unittest.TestCase):
    def test_offset_pose_cannot_make_a_recorded_corner_straight(self):
        g = Guide(
            [
                Mark(3, Pose(0, 0, 0), 3),
                Mark(2, Pose(1, 0, 0), None),
                Mark(1, Pose(1, 1, 0), 1),
            ]
        )
        # The next two points appear collinear from here, but the route turns.
        self.assertEqual(g.hint(Pose(1, -0.9, 0))["frame"], 2)
        self.assertFalse(g.reached(Pose(1, 1, 0)))

    def test_missed_intermediate_still_detects_terminal(self):
        g = final_leg()
        g.hint(Pose(-1.16, 0.77, -1.76))
        self.assertTrue(g.reached(Pose(-1.31, -2.76, 1.94)))
        h = g.hint(Pose(-1.31, -2.76, 1.94))
        self.assertTrue(h["near"])
        self.assertEqual(h["frame"], 65)
        self.assertEqual(h["next_place"], 25)

    def test_passed_sample_on_straight_does_not_cause_u_turn(self):
        g = final_leg()
        g.hint(Pose(-1.16, 0.77, -1.76))
        # Already past 66 longitudinally, lateral offset kept us outside its circle.
        h = g.hint(Pose(-0.70, -1.51, -math.pi / 2))
        self.assertEqual(h["frame"], 65)
        self.assertFalse(h["near"])

    def test_no_jump_over_corner_or_named_place(self):
        for middle in [Mark(2, Pose(1, 0, 0), None), Mark(2, Pose(1, 0, 0), 7)]:
            g = Guide(
                [Mark(3, Pose(0, 0, 0), 8), middle, Mark(1, Pose(0.1, 0.2, 0), 1)]
            )
            self.assertFalse(g.hint(Pose(0, 0, 0))["near"])
            self.assertFalse(g.reached(Pose(0.1, 0.2, 0)))
        g = Guide(
            [
                Mark(3, Pose(3, 0, 0), 8),
                Mark(2, Pose(1, 0, 0), 7),
                Mark(1, Pose(0, 0, 0), 1),
            ]
        )
        self.assertFalse(g.hint(Pose(0, 0, 0))["near"])

    def test_trajectory_follows_recorded_line_and_preserves_model_stop(self):
        from course import StraightCourse

        g = final_leg()
        g.hint(Pose(-1.16, 0.77, -1.76))
        pred = dict(
            speed=[0.45, 0, 0],
            stop=False,
            waypoints=[[0.15 * i, 0, 0] for i in range(1, 11)],
        )
        for side in [-1, 1]:
            pose = Pose(-1.33 + side * 0.28, 0.1, -math.pi / 2)
            course = StraightCourse()
            x, y, w = course.command(pred, vars(pose), guide=g)
            self.assertEqual([x, y], [0.45, 0])
            self.assertLess(side * w, 0)
            self.assertEqual(
                course.command(dict(pred, stop=True), vars(pose), guide=g), [0, 0, 0]
            )
            self.assertIsNone(
                course.command(dict(pred, speed=[0, 0, 0.94]), vars(pose), guide=g)
            )

    def test_no_motion_after_entering_goal_during_inference(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = c.worker = Run(c)
        r.j = Journey([dict(kind="return", goal="起点")], 25)
        g = r.trail.active = final_leg()
        g.hint(Pose(-1.16, 0.77, -1.76))
        nav = MagicMock()
        photo = adapters.sample()

        def update(x, y):
            c.feedback.track.rows.append(dict(t=time.monotonic(), x=x, y=y, yaw=1.7))

        update(-1.09, -3.71)

        def predict(*args):
            if nav.step.call_count == 3:
                update(-1.31, -2.76)
            if nav.step.call_count > 3:
                return dict(speed=[0, 0, 0], stop=True)
            return dict(speed=[0.45, 0, 0], stop=False)

        nav.step.side_effect = predict
        with (
            patch.object(c.engines, "open", return_value=nav),
            patch.object(r, "wait_authorization"),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "emit") as emit,
        ):
            r.segment("vlnce", "Go")
            emit.assert_not_called()
            self.assertFalse(r.j.done)
            self.assertEqual(r.stops, 0)
