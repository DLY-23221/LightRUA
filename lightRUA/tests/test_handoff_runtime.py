"""Station change, retained target, and live evidence. In-memory devices only."""

import math
import unittest
from unittest.mock import Mock, patch

import near_field
import test_recovery_plan
import test_departure
from run_contracts import FrontInterrupted
from trail import Pose


class Handoff(unittest.TestCase):
    def setUp(self):
        f = test_departure.StationExit()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r, self.c = r, c = f.r, f.c
        self.addCleanup(r.tools.close)
        self.addCleanup(r.tree.close)
        ex = r.executive
        ex.enter(0, f.steps[0])
        ex.landmark.accept(dict(f.plant, action="arrived"), f.pose, f.gen, f.pic)
        r.j.index = 1
        ex.enter(1, r.j.current)
        r.trail.bind(f.gen)
        r.watch_visual = True
        self.row = dict(t=10.0, x=f.pose.x, y=f.pose.y, yaw=f.pose.yaw)
        c.feedback.track.rows.append(self.row)
        c.feedback.sending = Mock()
        c.owner = "tab"
        c.last_beat = self.now = 10.0
        self.enterContext(
            patch.object(type(r), "clock", Mock(monotonic=lambda: self.now))
        )
        self.motor = c.motor = Mock(ready=True, moving=False, requires_front=True)
        self.sensor = c.camera.proximity = near_field.Monitor()
        self.addCleanup(self.sensor.close)
        self.velocity = [0.4394, 0.0596, 0.2799]

    def set_bearing(self, angle):
        self.r.executive.exit_landmark.arrival_ray = (
            Pose.from_row(self.row),
            self.row["yaw"] + math.radians(angle),
            self.c.feedback.track.generation,
        )

    def test_shared_axis_can_drive_and_update_without_declaring_arrival(self):
        r, c = self.r, self.c
        self.set_bearing(5)
        self.sensor.publish(9.90, near_field.Reading("open"))
        speed = [0.446, 0.0005, 0.0021]
        self.assertEqual(r.departure_command(speed), speed)
        r.emit(speed, 9.6)
        co = Mock()
        co.command.return_value = speed
        r.arm_plan(co, {}, 9.6, self.row, None, 10.0)
        self.now = 10.05
        c.feedback.track.rows.append(dict(self.row, t=self.now))
        r.control_tick(self.now)
        self.assertEqual(
            [a.args[0] for a in self.motor.send.call_args_list], [speed, speed]
        )
        self.assertFalse(r.exit_conflict)
        self.assertFalse(r.j.done)
        self.assertEqual(sum(e["kind"] == "departure_shared" for e in r.pending), 1)

    def test_overlapping_arc_still_obeys_live_brake(self):
        self.set_bearing(27.6)
        self.sensor.publish(9.9, near_field.Reading("stop"))
        with self.assertRaises(FrontInterrupted):
            speed = self.r.departure_command(self.velocity)
            self.r.emit(speed, 9.6)
        self.assertFalse(any(any(a.args[0]) for a in self.motor.send.call_args_list))
        self.assertEqual(self.r.front_trip.level, "stop")

    def test_new_flank_evidence_between_proposal_and_dispatch_cancels_arc(self):
        from run_contracts import StalePrediction

        self.set_bearing(-40)
        self.sensor.publish(9.9, near_field.Reading("open"))
        speed = self.r.departure_command(self.velocity)
        self.sensor.publish(
            9.98, near_field.Reading("slow", "left", (0.05,) + (0.5,) * 12)
        )
        with self.assertRaises(StalePrediction):
            self.r.emit(speed, 9.6)
        self.assertTrue(self.r.exit_conflict)
        self.assertFalse(any(any(a.args[0]) for a in self.motor.send.call_args_list))

    def test_old_bearing_does_not_survive_odometry_reset(self):
        self.assertIsNone(
            self.r.executive.exit_bearing(Pose.from_row(self.row), 123456)
        )
        self.assertIsNone(self.r.executive.exit_landmark)


class Recovery(unittest.TestCase):
    def test_active_scan_cannot_claim_reacquisition_without_an_absent_before_frame(
        self,
    ):
        import observation_runtime

        f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        f.c.motor = Mock()
        self.addCleanup(setattr, f.c, "motor", None)
        with (
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(r, "execute_turn", side_effect=f.turn),
            patch.object(r, "await_stop"),
            patch.object(f.c.feedback.track, "view", return_value={"still": True}),
        ):
            self.assertTrue(r.wait_for_scene(f.pic, "遮挡"))
        key = (1, 0, r.j.current["goal"])
        observation_runtime.record_recovery_effect(
            r, key, Pose(f.x, 0, f.yaw), 1e12, True
        )
        event = next(e for e in r.pending if e["kind"] == "recovery_evidence")
        self.assertFalse(event["productive"])
        self.assertEqual(event["effect"], "new_view")
        self.assertEqual(event["source"], "active_observation")

    def test_station_change_does_not_retrace_previous_leg_before_attempting_views(self):
        f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        with (
            patch.object(f.r.executive, "exit_bearing", return_value=0.0),
            patch.object(f.r, "map_hint", return_value=None),
        ):
            self.assertTrue(f.run_recovery())
        self.assertEqual(f.actions, ["turn"])

    def test_failed_first_scan_at_same_pose_retries_other_view(self):
        f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.exit_conflict = True
        r.exit_side = "left"
        angles = []

        def rotate(angle):
            angles.append(angle)
            return False if len(angles) == 1 else f.turn(angle)

        with (
            patch.object(r, "map_hint", return_value=None),
            patch.object(r, "ask", side_effect=f.ask),
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(r, "execute_turn", side_effect=rotate),
            patch.object(type(r), "clock", Mock(monotonic=lambda: f.t)),
        ):
            self.assertTrue(r.recover_plan({}, f.t, f.pic, "近侧"))
        self.assertEqual(angles, [-20, 35])
        self.assertEqual(
            [e["effect"] for e in r.pending if e["kind"] == "recovery_evidence"],
            ["failed"],
        )
        self.assertEqual(r.j.index, 1)

    def test_exhausted_preferred_side_uses_new_supported_direction(self):
        f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.exit_conflict = True
        key = (1, 0, r.j.current["goal"])
        with (
            patch.object(
                r.executive,
                "exit_bearing",
                side_effect=lambda p, g: math.radians(5) - p.yaw,
            ),
            patch.object(r, "map_hint", return_value=None),
        ):
            self.assertTrue(f.run_recovery())
            self.assertLess(f.yaw, 0)
            after = Pose(f.x, 0, f.yaw)
            r.recovery_history.after(key, after, 1e12, True)
            self.assertTrue(f.run_recovery())
            self.assertEqual(f.actions, ["turn", "turn"])
            self.assertGreater(f.yaw, 0)
            self.assertEqual(r.j.index, 1)


class ActiveRecovery(unittest.TestCase):
    def fixture(self, observed):
        import mission_runtime as mission
        from test_front_supervisor import RecoveryLoop

        f = RecoveryLoop()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.j.current.update(kind="go", goal="展厅东门")
        r.trail.active = None
        r.trail.points.clear()
        r.trail.bind(r.c.feedback.track.generation)
        f.yaw = 0
        r.replans = []
        seen = []

        def observe(run, turn):
            run.bind_step()
            turn.kind = "go"
            turn.obs = dict(
                action="navigate", target_visible=True, target_consistent=True
            )
            turn.stamp, turn.jpeg = run.frame()
            turn.action = turn.obs["action"]
            if len(f.commands) == 2 and not seen:
                turn.action = observed
            return None

        def interrupt(run, turn):
            if len(f.commands) == 2 or seen:
                return "yield " + turn.action
            # Simulate two model pivots at the same place that both hit a short brake.
            run.tools.call("turn_relative", -35)
            self.fail("old skill resumed")

        def rotate(degrees):
            if len(f.commands) < 2:
                return f.rotate(degrees)
            seen.append(degrees)
            f.yaw += math.radians(degrees)
            f.advance(0.05)
            return True

        f.patch(r, "execute_turn", rotate)
        f.patch(r, "map_hint", Mock(return_value={"bearing_deg": -25}))
        f.patch(mission, "STAGES", (observe, mission.change_approach, interrupt))
        return f, seen

    def test_same_spot_two_cleared_brakes_change_skill_before_retry(self):
        f, seen = self.fixture("navigate")
        self.assertEqual(f.r.execute(), "yield navigate")
        self.assertEqual(len(seen), 1)
        self.assertEqual(f.r.j.index, 1)
        self.assertTrue(
            any(e["kind"] == "replan_result" and e["success"] for e in f.r.pending)
        )
        self.assertFalse(f.r.j.done)
        self.assertFalse(f.c.motor.moving)
        self.assertFalse(f.r.ask.called)

    def test_arrival_after_braking_has_priority_over_new_movement(self):
        f, seen = self.fixture("arrived")
        self.assertEqual(f.r.execute(), "yield arrived")
        self.assertFalse(seen)
