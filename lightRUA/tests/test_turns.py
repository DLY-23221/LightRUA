import math
import unittest
from unittest.mock import patch

from test_odometry import row, stationary

import adapters
from live import Live, Run
from odometry import wrap


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.c = Live(":memory:")
        self.addCleanup(self.c.close)
        self.c.active = True
        self.c.text = "右转"
        self.c.driving = True
        self.now = 101.05
        self.fb = self.c.feedback
        stationary(self.fb.track)
        with patch("feedback.time.monotonic", return_value=self.now):
            self.fb.begin_drive()
        self.speed = 0
        self.sign = 1
        self.commands = []
        self.photo = adapters.sample()
        self.i = 21

    def sleep(self, seconds):
        self.i += 1
        self.now = 100 + self.i * 0.05
        yaw = self.fb.track.rows[-1]["yaw"]
        sample = row(self.i, angle=wrap(yaw + self.speed * self.sign * 0.05))
        sample["omega"] = abs(self.speed)
        if hasattr(self, "xy"):
            sample["x"], sample["y"] = self.xy
        self.fb.track.add(sample)
        if self.speed:
            self.fb.motion_seen = True
        self.fb.check(self.now)

    def send(self, speed, deadline=None):
        self.commands.append(speed)
        self.speed = speed[2]

    def execute(self, ask=None):
        from unittest.mock import Mock

        self.c.authorized = True
        self.c.owner = "tab"
        self.c.motor = Mock(ready=True)
        self.c.motor.send.side_effect = self.send
        self.r = r = self.c.worker = Run(self.c)

        def frame():
            self.c.last_beat = self.now
            return self.now, self.photo

        with (
            patch.object(r, "frame", side_effect=frame),
            patch("live.time.monotonic", side_effect=lambda: self.now),
            patch("live.time.sleep", side_effect=self.sleep),
            patch.object(
                r, "ask", side_effect=ask or AssertionError("纯转向不调用千问")
            ),
            patch.object(
                self.c.engines, "open", side_effect=AssertionError("纯转向不调用导航")
            ),
        ):
            return r.execute()

    @patch("rua_runtime.local_plan", return_value=None)
    def test_recorded_plan_turns_once_before_checking_box(self, _fallback):
        # Replay the recorded cloud plan. The same text now also compiles locally.
        self.check_chair_box(True)

    def test_local_turn_does_not_invent_spatial_qualifiers(self):
        self.check_chair_box(False)

    def check_chair_box(self, cloud):
        self.c.text = "走到椅子跟前，然后右转，走到黄色纸箱跟前，然后回到起点停下"
        steps = [
            dict(kind="go", goal=g)
            for g in ("走到前方中间的椅子跟前", "右转", "走到右侧的黄色纸箱跟前")
        ]
        steps.append(dict(kind="return", goal="回到起点停下"))
        if not cloud:
            steps[0]["goal"] = "走到椅子跟前"
            steps[2]["goal"] = "走到黄色纸箱跟前"
        observed = []

        def ask(name, ctx, images):
            if name == "plan":
                self.assertTrue(cloud)
                return dict(steps=steps)
            if name == "inspect_arrival":
                return dict(proximity="near", evidence="地标近景")
            goal = ctx["current"]["goal"]
            observed.append(goal)
            if "纸箱" in goal:
                self.assertIn("右转", ctx["completed_turn"])
                self.assertIsNone(self.fb.expected_stop)
                self.assertEqual(self.commands[-1], [0, 0, 0])
                self.assertAlmostEqual(self.fb.track.turn, -90, delta=6)
            self.sleep(0.05)
            return dict(
                action="arrived",
                target_visible=True,
                match=ctx["destination"] or 0,
                scene="展厅",
                instruction="Stop",
                evidence="已到达",
            )

        # Turning in place at the chair cannot complete the walk to the box.
        # End this static simulation when the robot parks to monitor the scene.
        with patch.object(Run, "wait_for_scene", return_value=None) as wait:
            result = self.execute(ask)
        wait.assert_called_once()
        self.assertEqual(observed[:2], [steps[0]["goal"]] * 2)
        self.assertTrue(observed[2:])
        self.assertEqual(set(observed[2:]), {steps[2]["goal"]})
        self.assertIn("尚未离开上一站", result)
        self.assertEqual(self.r.telemetry.index, 2)
        self.assertEqual(self.commands.count([0, 0, 0]), 1)

    def test_terminal_turn_stops_without_an_extra_walk(self):
        from turns import compile_turns

        steps = [dict(kind="go", goal="去椅子"), dict(kind="go", goal="向右转90度")]
        route = compile_turns("去椅子，然后右转，然后停下", steps)
        self.assertEqual(route[-1]["kind"], "turn")
        self.assertEqual(len(route), 2)

    def test_live_turn_route_and_return_via_chair(self):
        self.return_route(False, retrace=True)

    def test_live_return_then_face_prior_landmark(self):
        self.return_route(True)

    def return_route(self, face, retrace=False):
        self.c.text = "走到椅子，然后右转，走到纸箱，然后回到起点"
        if retrace:
            self.c.text = self.c.text.replace("回到起点", "沿原路回到起点")
        if face:
            self.c.text += "并面向找到的纸箱停下"
        steps = [dict(kind="go", goal=g) for g in ("椅子", "右转", "纸箱")] + [
            dict(kind="return", goal="起点")
        ]
        expected = [(2, 0), (2, -2)] + ([(2, 0)] if retrace else []) + [(0, 0)]
        positions = iter(expected)
        legs = []
        self.xy = (0, 0)

        def segment(r, task, instruction):
            r.remember(*r.frame())
            target = next(positions)
            for _ in range(40):
                self.xy = tuple(
                    v + (end - v) / (40 - _) for v, end in zip(self.xy, target)
                )
                self.sleep(0.05)
                r.remember(*r.frame())
            for _ in range(18):
                self.sleep(0.05)
            r.sent = r.executive.translation_requested = True
            legs.append(self.xy)

        def ask(name, ctx, images):
            if name == "plan":
                return dict(steps=steps)
            if name == "inspect_arrival":
                return dict(proximity="near", evidence="地标近景")
            self.sleep(0.05)
            if "route" in ctx:
                route = ctx["route"]
                self.assertEqual(ctx["destination"], 1)
                self.assertEqual(len(images), len(ctx["references"]) + 1)
                if len(legs) == 2:
                    self.assertEqual(ctx["waypoints"], [2, 1] if retrace else [1])
                if route["can_align"]:
                    action = "align"
                else:
                    action = "arrived" if route["near"] else "navigate"
            else:
                action = (
                    "arrived"
                    if self.xy
                    == {"椅子": (2, 0), "纸箱": (2, -2)}[
                        ctx["current"]["goal"].removeprefix("走到")
                    ]
                    else "navigate"
                )
            return dict(
                action=action,
                target_visible=True,
                match=1 if action == "arrived" and "route" in ctx else 0,
                scene="展厅",
                instruction="walk",
                evidence="核验",
            )

        with patch.object(Run, "segment", segment):
            result = self.execute(ask)
        self.assertEqual(self.r.telemetry.index, 5 if face else 4, result)
        if face:
            self.assertIn("末段航向", result)
            self.assertAlmostEqual(
                self.fb.track.rows[-1]["yaw"], -math.pi / 4, delta=0.14
            )
        self.assertEqual(legs, expected)
        self.assertEqual(self.r.telemetry.current, 1)
        self.assertEqual([3, 1] in self.c.db.view(self.c.site)["links"], not retrace)
        if not face:
            self.assertEqual(self.c.db.route(self.c.site)[-1]["node"], 1)

    def test_right_only(self):
        self.execute()
        self.assertTrue(self.commands)
        self.assertTrue(all(x == y == 0 and w <= 0 for x, y, w in self.commands))
        self.assertEqual(self.commands[-1], [0, 0, 0])
        self.assertAlmostEqual(self.fb.track.turn, -90, delta=6)
        self.assertEqual(self.fb.track.phase, "stopped")
        self.assertIsNone(self.fb.expected_stop)
        self.assertEqual(self.r.telemetry.index, 1)

    def test_left_wrapped(self):
        self.c.text = "向左转45度然后停下"
        for sample in self.fb.track.rows:
            sample["yaw"] = math.radians(170)
        self.execute()
        self.assertTrue(all(x == y == 0 and w >= 0 for x, y, w in self.commands))
        self.assertAlmostEqual(self.fb.track.turn, 45, delta=6)

    def test_reverse_brakes_early(self):
        self.sign = -1
        with self.assertRaisesRegex(RuntimeError, "反向"):
            self.execute()
        self.assertEqual(self.commands[-1], [0, 0, 0])
        self.assertLess(self.fb.track.turn, 10)
        self.assertEqual(self.r.telemetry.index, 0)

    def test_does_not_spin_forever(self):
        self.sign = 0
        with self.assertRaisesRegex(RuntimeError, "进展|超时"):
            self.execute()
        self.assertEqual(self.commands[-1], [0, 0, 0])
        self.assertEqual(self.r.telemetry.index, 0)

    def test_preview_does_not_move(self):
        self.c.driving = False
        self.assertIn("预览", self.execute())
        self.assertFalse(self.commands)
        self.assertEqual(self.r.telemetry.index, 0)

    def test_route_with_merged_or_separate_turn(self):
        from turns import compile_turns

        text = "走到椅子跟前，然后右转，走到黄色纸箱跟前，然后回到起点停下"
        for goals in [["右转，走到黄色纸箱跟前"], ["右转", "走到右侧的黄色纸箱跟前"]]:
            steps = [dict(kind="go", goal=g) for g in ["椅子", *goals]] + [
                dict(kind="return", goal="起点")
            ]
            compiled = compile_turns(text, steps)
            self.assertEqual(
                [s["kind"] for s in compiled], ["go", "turn", "go", "return"]
            )
            self.assertEqual(compiled[1]["degrees"], -90)
            self.assertIn("纸箱", compiled[2]["goal"])

    def test_no_invented_or_reversed_turns(self):
        from turns import compile_turns

        for text, goal in [
            ("不要右转", "右转"),
            ("右转，去纸箱", "左转"),
            ("右转，去纸箱", "去纸箱"),
        ]:
            with self.subTest(text=text, goal=goal), self.assertRaises(ValueError):
                compile_turns(text, [dict(kind="go", goal=goal)])
        steps = [dict(kind="go", goal="走到右侧的黄色纸箱")]
        self.assertEqual(compile_turns("走到右侧的黄色纸箱", steps), steps)
