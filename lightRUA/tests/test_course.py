import math
import time
import unittest
from unittest.mock import MagicMock, patch

import adapters
from course import StraightCourse, direct
from live import Live, Run
from planner import Journey
from streams import Navigator

PROMPT = "Walk straight ahead along the dark carpet toward the white chair placed near the wooden pillar and green plant; stop when you reach the chair. Do not cross any closed doors or stairs."
LINE = [[0.15 * n, 0.0, 0.0] for n in range(1, 11)]
# Representative cumulative waypoints from the starting view, including the early left hook.
HOOK = [
    [0, 0, 0.31],
    [0.14, 0.05, 0.33],
    [0.28, 0.10, 0.28],
    [0.43, 0.13, 0.19],
    [0.58, 0.14, 0],
    [0.73, 0.14, -0.13],
    [0.88, 0.11, -0.2],
    [1.02, 0.07, -0.32],
    [1.16, 0.01, -0.45],
    [1.28, -0.06, -0.53],
]
STOP = dict(stop=True, speed=[0, 0, 0])


def predict(path):
    nav = Navigator.__new__(Navigator)
    nav.seq, nav.dt, nav.horizon, nav.task = 0, 0.1, 10, "vlnce"
    nav.call = MagicMock(
        return_value=dict(seq=0, stop=False, actions=dict(actions=path))
    )
    return nav.step(b"image", PROMPT)


class TestCourse(unittest.TestCase):
    def test_landmark_allows_turn_then_arc_even_if_planner_wrote_straight(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        c.text = "走到绿植立柱跟前，再走到白色大门旁灭火器跟前，再回到起点停下"
        r = Run(c)
        r.j = Journey(
            [
                dict(kind="go", goal="走到绿植立柱跟前"),
                dict(kind="go", goal="走到白门旁灭火器"),
                dict(kind="return", goal="回起点"),
            ],
            None,
        )
        r.j.index = 1
        r.visual_leg = True
        # 98fd19ff, last prediction. First sample is a pivot, then an arc.
        turn = predict(
            [
                [0.0034, -0.0022, 0.3159],
                [0.143, 0.051, 0.347],
                [0.285, 0.099, 0.304],
                [0.431, 0.14, 0.245],
                [0.579, 0.173, 0.187],
                [0.727, 0.198, 0.132],
                [0.877, 0.211, 0.016],
                [1.029, 0.213, 0.023],
                [1.179, 0.215, 0.02],
                [1.329, 0.217, 0.008],
            ]
        )
        arc = predict([[0.14 * i, 0.04 * i, 0.04 * i] for i in range(1, 11)])
        nav = MagicMock()
        nav.step.side_effect = [turn] * 3 + [arc, STOP]
        photo = adapters.sample()
        with (
            patch.object(c.engines, "open", return_value=nav),
            patch.object(r, "wait_authorization"),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "emit") as emit,
        ):
            self.assertIsNone(
                r.segment(
                    "vlnce",
                    "Walk straight ahead to the red extinguisher to the left of the white door and stop.",
                )
            )
        self.assertEqual(
            [a.args[0] for a in emit.call_args_list], [turn["speed"], arc["speed"]]
        )
        self.assertNotIn("straight", r.telemetry.local)
        self.assertIn("left of the white door", r.telemetry.local)
        self.assertEqual(r.stops, 1)

    def test_forward_prefix_bends_gradually_on_the_approach(self):
        # Last rejected prediction of 62e6c752, in the camera frame.
        arc = [
            [0.149, 0, -0.002],
            [0.299, 0, -0.014],
            [0.45, -0.006, -0.057],
            [0.60, -0.02, -0.14],
            [0.748, -0.049, -0.258],
            [0.891, -0.096, -0.379],
            [1.029, -0.158, -0.468],
            [1.164, -0.229, -0.508],
            [1.297, -0.304, -0.514],
            [1.431, -0.378, -0.502],
        ]
        for sign in (-1, 1):
            cmd = StraightCourse().command(
                predict([[x, sign * y, sign * a] for x, y, a in arc]), None
            )
            self.assertIsNotNone(cmd)
            self.assertAlmostEqual(cmd[0], 0.447)
            self.assertTrue(-0.3 < cmd[2] * sign < 0)
        self.assertIsNone(
            StraightCourse().command(predict(arc[:5] + [[0.6, -0.8, -1]] * 5), None)
        )

    def test_straight_wording_does_not_veto_local_turns(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        c.text = "沿地毯直行到绿植立柱附近"
        r = Run(c)
        r.j = Journey([dict(kind="go", goal="走到绿植立柱附近")], None)
        nav = MagicMock()
        nav.step.side_effect = [predict(HOOK)] * 4 + [STOP]
        photo = adapters.sample()
        with (
            patch.object(c.engines, "open", return_value=nav),
            patch.object(r, "wait_authorization"),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "emit") as emit,
        ):
            result = r.segment(
                "vlnce",
                "Walk straight ahead along the black carpet toward the green potted plant beside the wooden pillar on the right, and stop near the plant. Do not enter any doors.",
            )
        self.assertIsNone(result)
        self.assertEqual(
            [a.args[0] for a in emit.call_args_list], [predict(HOOK)["speed"]] * 2
        )

    def test_guide_is_a_cue_not_a_veto(self):
        from course import LocalCourse
        from trail import Pose

        guide = MagicMock()
        guide.lookahead.return_value = Pose(1, 0.4, 0)
        row = dict(x=0, y=0, yaw=0)
        co = LocalCourse()
        for pred in (predict(HOOK), predict([[0, 0.1 * n, 0] for n in range(1, 11)])):
            self.assertEqual(co.command(pred, row, guide), pred["speed"])
        self.assertGreater(co.command(predict(LINE), row, guide)[2], 0)
        self.assertEqual(co.command(STOP, row, guide), [0, 0, 0])

    def test_intent(self):
        for text in [
            PROMPT,
            "Move straight forward for a short distance and stop.",
            "Walk straight ahead to the white chair in front of you and stop.",
        ]:
            self.assertTrue(direct(text))
        for text in [
            "Turn right",
            "Walk straight ahead then turn left",
            "Walk straight towards the chair on the left",
            "Go around the boxes",
            "Do not walk straight ahead",
            "Walk straight ahead, avoiding the chair",
        ]:
            self.assertFalse(direct(text))

    def test_hook_and_mirror_cannot_start_motion_or_force_forward(self):
        for sign in [1, -1]:
            pred = predict([[x, sign * y, sign * a] for x, y, a in HOOK])
            self.assertEqual(len(pred["waypoints"]), 10)
            self.assertIsNone(StraightCourse().command(pred, None))
        self.assertIsNone(
            StraightCourse().command(
                predict([[0.08 * i, 0.11 * i, 0.3] for i in range(1, 11)]), None
            )
        )

    def test_forward_first_step_keeps_pace_without_replaying_transient_yaw(self):
        for sign in [1, -1]:
            pred = predict([[0.15, 0.02 * sign, 0.16 * sign]] + LINE[1:])
            x, y, w = StraightCourse().command(pred, None)
            self.assertAlmostEqual(x, 0.45)
            self.assertEqual(y, 0)
            self.assertLess(abs(w), 0.01)
        self.assertEqual(StraightCourse().command(predict(LINE), None), [0.45, 0, 0])
        self.assertEqual(StraightCourse().command(STOP, None), [0, 0, 0])

    def test_drift_in_start_frame_and_angle_wrap(self):
        pred = predict(LINE)
        for sign in (1, -1):
            control = StraightCourse()
            base = dict(x=7, y=2, yaw=sign * (math.pi - 0.04))
            self.assertEqual(control.command(pred, base), [0.45, 0, 0])
            yaw = control.command(pred, dict(base, yaw=sign * (-math.pi + 0.06)))[2]
            self.assertTrue(-0.2 < yaw * sign < 0)
            side = control.command(pred, dict(base, y=2 - 0.15 * sign))[2]
            self.assertLess(side * sign, 0)

    def test_live_segment_with_three_pivots_before_forward_then_stop(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        c.text = "直行到椅子跟前再右转"
        r = Run(c)
        r.j = Journey(
            [dict(kind="go", goal="直行到椅子跟前"), dict(kind="turn", goal="右转")],
            None,
        )
        nav = MagicMock()
        photo = adapters.sample()
        nav.step.side_effect = [predict(HOOK)] * 3 + [predict(LINE), STOP]
        with (
            patch.object(c.engines, "open", return_value=nav),
            patch.object(r, "wait_authorization"),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "emit") as emit,
        ):
            r.segment("vlnce", PROMPT)
            self.assertEqual(
                [call.args[0] for call in emit.call_args_list],
                [predict(HOOK)["speed"], [0.45, 0, 0]],
            )
            self.assertEqual(r.stops, 1)
            emit.reset_mock()
            nav.step.side_effect = [predict(HOOK)] * 3 + [STOP]
            r.j = Journey([dict(kind="go", goal="走到绿植旁")], None)
            r.text = "走到绿植旁"
            r.segment("vlnce", "Turn left toward the plant.")
            self.assertEqual(emit.call_args.args[0], [0, 0, 0.93])

    def test_closed_loop_rejects_sustained_left_bias(self):
        pred = predict([[0.15 * i, 0.01 * i, 0.15] for i in range(1, 11)])
        ctrl = StraightCourse()
        x = y = yaw = 0.0
        for i in range(32):
            vx, vy, w = ctrl.command(pred, dict(x=x, y=y, yaw=yaw))
            dt = 0.26 if i % 2 else 0.4
            x += dt * vx * math.cos(yaw)
            y += dt * vx * math.sin(yaw)
            yaw += dt * (w + 0.03)
        self.assertGreater(x, 4.0)
        self.assertLess(abs(y), 0.08)
        self.assertLess(abs(yaw), 0.02)

    def test_measured_spin_reobserves_same_goal_before_more_motion(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        c.text = "直行到椅子前"
        r = Run(c)
        r.j = Journey([dict(kind="go", goal="到椅子前")], None)
        photo = adapters.sample()
        observation = dict(action="navigate", scene="展厅", instruction=PROMPT, match=0)
        nav = MagicMock()

        def spin(*args):
            if nav.step.call_count == 3:
                r.rotated = True
            return predict(HOOK)

        nav.step.side_effect = spin
        with (
            patch.object(c.engines, "open", return_value=nav),
            patch.object(
                r, "observe", side_effect=[(observation, 0, photo), InterruptedError()]
            ) as observe,
            patch.object(r, "wait_authorization"),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "emit") as emit,
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
            self.assertEqual(r.j.index, 0)
            emit.assert_not_called()
            self.assertEqual(r.stops, 0)
            self.assertIn("平移进展不足", observe.call_args.args[1])
            self.assertEqual(nav.step.call_count, 3)
