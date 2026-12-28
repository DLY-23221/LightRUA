"""Delayed LightNav arcs with current odometry and a live depth monitor."""

import unittest
from unittest.mock import Mock
from course import ContinuousCourse
from near_field import Reading, Monitor
from run_contracts import StalePrediction
from trail import Pose
import test_motion_interlock


class ControlHorizon(unittest.TestCase):
    def setUp(self):
        f = self.f = test_motion_interlock.DispatchBarrier()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = self.r = f.r
        self.addCleanup(r.tools.close)
        self.addCleanup(r.tree.close)
        self.rows = self.f.c.feedback.track.rows
        self.rows.appendleft(dict(t=9.40, x=0, y=0, yaw=0))
        self.rows[-1]["x"] = 0.1
        r.trail.bind(f.c.feedback.track.generation)
        self.veto = Mock()
        self.veto.is_set.return_value = False
        self.pred = dict(
            speed=[0.45, 0, 0],
            waypoints=[[0.15 * k, 0, 0] for k in range(1, 11)],
            stop=False,
        )
        course = ContinuousCourse()
        self.initial = course.command(
            dict(self.pred, capture_pose=Pose(0, 0, 0)), self.rows[-1]
        )
        r.emit(self.initial, 9.40, path=self.pred["waypoints"])
        r.arm_plan(course, self.pred, 9.40, self.rows[-1], self.veto, 10.0)
        self.assertEqual(f.motor.send.call_count, 1)
        self.first_deadline = f.motor.send.call_args.args[1]

    def advance(self, now, depth="open", **change):
        t = now
        f = self.f
        f.now = f.c.last_beat = t
        row = dict(t=t, x=0.1 + (t - 10) * 0.45, y=0.015, yaw=0.04)
        row.update(change)
        self.rows.append(row)
        if depth:
            f.front.publish(t - 0.04, Reading(depth))
        self.r.control_tick(t)

    def test_valid_local_path_tracks_measured_pose_between_inferences(self):
        self.advance(10.07)
        self.advance(10.17)
        self.advance(10.27)
        self.assertEqual(self.f.motor.send.call_count, 4)
        self.assertLess(self.f.motor.send.call_args.args[0][2], 0)
        self.assertGreater(self.f.motor.send.call_args.args[1], self.first_deadline)
        self.assertLessEqual(self.f.motor.send.call_args.args[1], 10.40)
        self.assertTrue(self.r.pending[-1]["local_tracking"])
        self.assertEqual(self.r.pending[-1]["frame"], 9.4)
        self.advance(10.41)
        self.assertIsNone(self.r.plan)
        self.assertEqual(self.f.motor.send.call_count, 4)

    def test_no_current_depth_no_continuation(self):
        self.advance(10.1, None)
        self.assertEqual(self.f.motor.send.call_count, 1)
        self.advance(10.14)
        self.assertEqual(self.f.motor.send.call_count, 2)

    def test_stop_during_local_command_commit_reaches_supervisor(self):
        def interrupt(*_):
            self.f.front.publish(10.06, Reading("stop"))

        self.f.c.feedback.sending.side_effect = interrupt
        self.advance(10.08)
        self.assertIsNotNone(self.r.front_trip)
        self.assertEqual(self.r.front_trip.level, "stop")
        self.assertFalse(any(self.f.motor.send.call_args.args[0]))

    def test_source_error_during_local_update_cannot_clear_on_next_publication(self):
        def reset(*_):
            self.f.front.publish(10.05, Reading("error"))
            self.f.front.publish(10.06, Reading("open"))

        self.f.c.feedback.sending.side_effect = reset
        self.advance(10.08)
        self.assertIsNone(self.r.plan)
        self.assertFalse(any(self.f.motor.send.call_args.args[0]))

    def test_no_revival_after_previous_motor_deadline(self):
        self.advance(self.first_deadline + 0.01)
        self.assertEqual(self.f.motor.send.call_count, 1)
        self.assertIsNone(self.r.plan)

    def test_invalidates_on_stop_before_new_inference(self):
        self.advance(10.08)
        self.advance(10.10, "stop")
        self.assertFalse(any(self.f.motor.send.call_args.args[0]))
        self.assertEqual(self.r.front_trip.level, "stop")
        self.assertIsNone(self.r.plan)

    def test_unobserved_sensor_reset_invalidates_even_when_open_again(self):
        self.f.front.publish(9.95, Reading("error"))
        self.advance(10.10)
        self.assertEqual(self.f.motor.send.call_count, 1)

    def test_never_refreshes_raw_stale_model_response(self):
        self.f.now = 10.12
        with self.assertRaises(StalePrediction):
            self.r.emit(self.initial, 9.40, path=self.pred["waypoints"])
        self.assertEqual(self.f.motor.send.call_count, 1)

    def test_changed_generation_owner_sensor_or_veto_retires_plan(self):
        for kind in (
            "generation",
            "owner",
            "sensor",
            "veto",
            "route",
            "braking",
            "stale",
            "side",
            "retired",
        ):
            with self.subTest(kind=kind):
                if kind != "generation":
                    f = ControlHorizon()
                    f.setUp()
                    self.addCleanup(f.doCleanups)
                else:
                    f = self
                c = f.f.c
                if kind == "generation":
                    c.feedback.track.generation += 1
                if kind == "owner":
                    c.owner = "another"
                if kind == "sensor":
                    c.camera.proximity = f.f.front = Monitor()
                    self.addCleanup(c.camera.proximity.close)
                if kind == "veto":
                    f.veto.is_set.return_value = True
                if kind == "route":
                    f.r.watch_guide = Mock()
                if kind == "braking":
                    c.feedback.expected_stop = 10.05
                if kind == "retired":
                    f.r.j.index += 1
                if kind == "stale":
                    f.rows[-1]["t"] = 9.6
                f.advance(
                    10.09,
                    **(
                        {"t": 9.75}
                        if kind == "stale"
                        else {"y": 0.95}
                        if kind == "side"
                        else {}
                    ),
                )
                self.assertFalse(
                    any(any(a.args[0]) for a in f.f.motor.send.call_args_list[1:])
                )
