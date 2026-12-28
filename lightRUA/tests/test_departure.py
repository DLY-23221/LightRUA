"""Station handoff regression from 869924c9. All motion and API calls mocked."""

import time
import unittest
from unittest.mock import MagicMock, patch

import adapters
from near_field import Reading
from live import Live, Run
from planner import Journey, decide
from trail import Pose


class StationExit(unittest.TestCase):
    def setUp(self):
        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = self.r = c.worker = Run(c)
        self.steps = [
            dict(kind="go", goal="绿植立柱"),
            dict(kind="go", goal="白色大门左侧的红色灭火器"),
        ]
        r.j = Journey(self.steps, None)
        self.pic = adapters.sample()
        self.pose = Pose(3, -0.77, -0.195)
        self.gen = c.feedback.track.generation
        self.plant = dict(
            target_visible=True, target_identity="绿植白盆", target_x=510, base_y=820
        )
        self.log = []

    def simulate(
        self, sign=1, clearance="clear", after="clear", center=False, semantic=False
    ):
        r, c = self.r, self.c

        def ask(tool, ctx, images):
            if tool == "inspect_arrival":
                return dict(proximity="near", evidence="近处")
            if tool == "inspect_view":
                return dict(visible=True, near_ramp=False, ramp_path="none")
            self.log.append(("look", r.j.index, ctx))
            obs = dict(
                match=0,
                scene="立柱、白门",
                evidence="地面可见",
                target_consistent=True,
                near_ramp=False,
                clear_leg=True,
                ramp_path="none",
                instruction="Walk to the target.",
            )
            if r.j.index == 0:
                return dict(
                    obs,
                    **self.plant,
                    action="arrived",
                    aim_x=500,
                    sightings=[dict(step=1, image_x=500 + sign * 190)],
                )
            turned = any(e[0] == "turn" for e in self.log)
            return dict(
                obs,
                action="navigate",
                semantic=semantic,
                target_identity="白色大门左侧的红色灭火器",
                target_visible=True,
                base_y=575,
                target_x=500 + sign * (40 if turned else 190),
                aim_x=500 if turned or center else 500 + sign * 150,
                exit_path=after if turned else clearance,
            )

        def turn(angle):
            import math

            self.log.append(("turn", angle))
            self.pose = Pose(
                self.pose.x, self.pose.y, self.pose.yaw + math.radians(angle)
            )

        def move(*args):
            self.log.append(("move",))
            raise InterruptedError

        with (
            patch("live.paired_pose", side_effect=lambda *a: self.pose),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment", side_effect=move),
            patch.object(r, "execute_turn", side_effect=turn),
            patch.object(c.feedback.track, "view", return_value={"still": True}),
        ):
            try:
                r.execute()
            except InterruptedError:
                pass
        return [e[0] for e in self.log]

    def test_869924c9_turns_right_without_translation_before_new_view(self):
        self.assertEqual(
            self.simulate(), ["look", "look", "look", "turn", "look", "move"]
        )
        self.assertEqual(self.log[3][1], -15)
        self.assertIn("exit_landmark", self.log[2][2])
        self.assertEqual(self.r.j.index, 1)

    def test_visible_semantic_leg_aligns_once_then_hands_off(self):
        self.plant["target_x"] = 350
        with patch.object(
            self.r, "map_hint", return_value={"bearing_deg": -17, "observations": 2}
        ):
            self.assertEqual(
                self.simulate(semantic=True),
                ["look", "look", "look", "turn", "look", "move"],
            )
        self.assertEqual(self.log[3][1], -15)
        self.assertEqual(self.r.j.index, 1)

    def test_mirror_and_recheck_after_turn(self):
        actions = self.simulate(-1, clearance="turn_only", after="blocked")
        self.assertNotIn("move", actions)
        self.assertEqual(self.log[3], ("turn", 15))

    def test_inconclusive_observation_reorients_before_translation(self):
        self.assertEqual(
            self.simulate(clearance="unknown")[-3:], ["turn", "look", "move"]
        )
        self.assertIn(("turn", -19), self.log)

    def test_centered_target_can_share_previous_bearing_without_forced_scan(self):
        self.assertEqual(self.simulate(center=True), ["look", "look", "look", "move"])

    def test_exit_assessment_in_existing_observe(self):
        with patch("adapters.request_model", side_effect=TimeoutError) as request:
            with self.assertRaises(TimeoutError):
                decide(
                    "observe",
                    dict(
                        visual_leg=True,
                        lock_landmark=True,
                        current=self.steps[1],
                        exit_landmark={"identity": "绿植白盆"},
                    ),
                    [self.pic],
                )
        tool = request.call_args.args[0]["tools"][0]
        self.assertIn("exit_path", tool["parameters"]["required"])

    def test_live_left_flank_blocks_first_twist_and_feedback_update(self):
        r, c = self.r, self.c
        ex = r.executive
        ex.enter(0, self.steps[0])
        ex.landmark.accept(
            dict(self.plant, action="arrived"), self.pose, self.gen, self.pic
        )
        ex.enter(1, self.steps[1])
        row = dict(t=time.monotonic(), x=3, y=-0.77, yaw=self.pose.yaw - 0.24)
        c.feedback.track.rows.append(row)
        r.watch_visual = True
        c.motor = MagicMock()
        c.motor.moving = False
        c.last_beat = time.monotonic()
        speed = [0.4332, 0.0862, 0.4025]
        with (
            patch.object(r, "front_reading", return_value=Reading(
                "slow", "left", (0.06, 0.08) + (0.5,)*11, stamp=row["t"]
            )),
            patch.object(c.feedback, "sending"),
            patch.object(c.feedback, "stopped_command"),
        ):
            self.assertIsNone(r.departure_command(speed))
            self.assertIsNone(
                r.departure_command([0.43, -0.02, -0.10])
            )  # blocked until a fresh assessment
            r.exit_conflict = False
            self.assertIsNotNone(r.departure_command([0.43, -0.02, -0.10]))
            course = MagicMock()
            course.command.return_value = speed
            r.arm_plan(course, {}, row["t"], dict(t=row["t"] - 0.05), None, row["t"])
            r.control_tick(row["t"] + 0.01)
            self.assertTrue(r.exit_conflict)
            self.assertIsNone(r.plan)
            self.assertTrue(c.motor.send.called)
            self.assertTrue(
                all(not any(call.args[0]) for call in c.motor.send.call_args_list)
            )
            row["x"] += 0.6
            r.exit_conflict = False
            self.assertIsNotNone(r.departure_command(speed))

    def test_869924c9_first_command_with_near_flank_never_leaves_controller(self):
        r, c = self.r, self.c
        ex = r.executive
        ex.enter(0, self.steps[0])
        ex.landmark.accept(
            dict(self.plant, action="arrived"), self.pose, self.gen, self.pic
        )
        r.j.index = 1
        ex.enter(1, self.steps[1])
        r.visual_leg = True
        c.feedback.track.rows.append(
            dict(x=3, y=-0.77, yaw=-0.19657, t=time.monotonic())
        )
        pred = dict(
            stop=False,
            speed=[0.4332, 0.0862, 0.4025],
            waypoints=[
                [0.1444, 0.0287, 0.1342],
                [0.2914, 0.0357, -0.0483],
                [0.4326, 0.0106, -0.3253],
                [0.5604, -0.0542, -0.6259],
                [0.6671, -0.1552, -0.8853],
                [0.7517, -0.2775, -1.0351],
                [0.824, -0.4057, -1.067],
                [0.8963, -0.5285, -0.9973],
                [0.979, -0.6425, -0.8845],
                [1.0729, -0.7453, -0.7817],
            ],
        )
        nav = MagicMock()
        nav.step.side_effect = [pred] * 3 + [dict(stop=True, speed=[0, 0, 0])]
        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch.object(r, "front_reading", return_value=Reading(
                "slow", "left", (0.06, 0.08) + (0.5,)*11, stamp=time.monotonic()
            )),
            patch.object(r, "wait_authorization"),
            patch.object(c.engines, "open", return_value=nav),
            patch.object(r, "emit") as emit,
        ):
            outcome = r.segment(
                "vlnce",
                "Walk to the red fire extinguisher to the left of the white door.",
            )
        emit.assert_not_called()
        self.assertEqual(outcome, "recheck_course")
        self.assertIsNone(r.continuation)
        self.assertIsNone(r.plan)
        self.assertTrue(
            any(
                e["kind"] == "departure_flank"
                for e in c.db.events(r.site, r.trail.id)
            )
        )
