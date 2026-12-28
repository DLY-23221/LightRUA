"""Deterministic controller races using in-memory monitors and a fake motor."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from live import Live, Run
from near_field import Monitor, Reading
from planner import Journey
from run_contracts import FrontInterrupted, StalePrediction


class DispatchBarrier(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        c.owner = "tab"
        self.now = c.last_beat = 10.0
        clock = SimpleNamespace(monotonic=lambda: self.now)
        self.enterContext(patch.object(Run, "clock", clock))
        self.r = r = c.worker = Run(c)
        r.j = Journey([{"kind": "go", "goal": "展架"}], None)
        r.trail.bind(c.feedback.track.generation)
        r.watch_visual = True
        c.feedback.track.rows.append({"t": 10, "x": 0, "y": 0, "yaw": 0})
        c.feedback.sending = Mock()
        self.motor = c.motor = Mock(ready=True, moving=True, requires_front=True)
        self.front = c.camera.proximity = Monitor()
        self.front.publish(9.9, Reading("open"))
        self.scan = self.enterContext(patch.object(c, "scan"))
        self.scan.sectors.return_value = ("floor",) * 3
        self.speed = [0.2, 0, 0]

    def assert_no_motion(self):
        self.assertFalse(
            any(any(call.args[0]) for call in self.motor.send.call_args_list)
        )
        self.assertFalse(self.r.sent)
        self.assertFalse(any(e["kind"] == "request" for e in self.r.pending))

    def assert_trip(self, level, stamp):
        self.assert_no_motion()
        self.motor.send.assert_called_once_with([0, 0, 0])
        r = self.r
        self.assertIsNone(r.plan)
        self.assertIsNone(r.last_twist)
        self.assertIsNone(r.telemetry.pred)
        self.assertEqual(r.front_trip.at, self.now)
        self.assertEqual(r.front_trip.stamp, stamp)
        self.assertEqual(r.front_trip.level, level)
        self.assertEqual(r.front_trip.twist, tuple(self.speed))
        self.assertEqual(r.front_trip.generation, self.c.feedback.track.generation)
        self.assertEqual(r.front_trip.step, r.j.index)
        with self.assertRaises(FrontInterrupted) as error:
            r.check()
        self.assertIs(error.exception.trip, r.front_trip)
        self.assertEqual(sum(e["kind"] == "front_brake" for e in r.pending), 1)

    def test_stop_published_during_map_query(self):
        def update(*_):
            self.now = 10.05
            self.front.publish(10.01, Reading("stop"))
            return ("floor",) * 3

        self.scan.sectors.side_effect = update
        with self.assertRaises(FrontInterrupted) as error:
            self.r.emit(self.speed, 9.9)
        self.assertIs(error.exception.trip, self.r.front_trip)
        self.c.feedback.sending.assert_not_called()
        self.assert_trip("stop", 10.01)

    def test_last_read_after_feedback_can_still_veto(self):
        def update(*_):
            self.now = 10.11
            self.front.publish(10.05, Reading("stop"))

        self.c.feedback.sending.side_effect = update
        self.c.camera.frames.extend([(10.05, b"exact-jpeg"), (10.09, b"newer-jpeg")])
        with self.assertRaises(FrontInterrupted):
            self.r.emit(self.speed, 9.9)
        self.assert_trip("stop", 10.05)
        self.assertEqual(self.r.front_trip.sequence, 2)
        self.assertEqual(self.r.front_jpeg, b"exact-jpeg")
        self.assertNotIn("jpeg", repr(self.r.pending))
        self.assertNotIn("jpeg", repr(self.r.front_trip))

    def test_follow_never_retains_camera_bytes(self):
        self.r.j.current["kind"] = "follow"
        self.r.last_twist = self.speed
        self.front.publish(9.95, Reading("stop"))
        self.c.camera.frames.append((9.95, b"person"))
        self.r.control_tick(self.now)
        self.assert_trip("stop", 9.95)
        self.assertIsNone(self.r.front_jpeg)

    def test_stop_without_exact_frame_does_not_substitute_another_view(self):
        self.r.last_twist = self.speed
        self.front.publish(9.95, Reading("stop"))
        self.c.camera.frames.append((9.99, b"newer"))
        self.r.control_tick(self.now)
        self.assert_trip("stop", 9.95)
        self.assertIsNone(self.r.front_jpeg)

    def test_slow_during_map_query_uses_latest_frame_once(self):
        def update(*_):
            self.now = 10.05
            self.front.publish(10.01, Reading("slow"))
            return ("floor",) * 3

        self.scan.sectors.side_effect = update
        speed = self.r.emit(self.speed, 9.9)
        self.assertAlmostEqual(speed[0], 0.09)
        self.scan.sectors.assert_called_once()
        self.assertAlmostEqual(self.c.feedback.sending.call_args.args[0], self.now)
        self.assertEqual(self.motor.send.call_args.args[0], speed)

    def test_fresher_equivalent_slow_sample_does_not_brake_or_extend_lease(self):
        self.front.publish(9.95, Reading("slow"))

        def refresh(*_):
            self.now = 10.09
            self.front.publish(10.05, Reading("slow"))

        self.c.feedback.sending.side_effect = refresh
        result = self.r.emit(self.speed, 9.9)
        self.assertAlmostEqual(result[0], 0.09)
        self.assertAlmostEqual(self.motor.send.call_args.args[1], 9.95 + 0.32)

    def test_unowned_hardware_cannot_receive_a_nonzero_command(self):
        self.c.owner = None
        with self.assertRaisesRegex(RuntimeError, "监护"):
            self.r.emit(self.speed, 9.9)
        self.assert_no_motion()
        self.c.feedback.sending.assert_not_called()

    def test_feedback_worker_replaced_without_version_change(self):
        def replace(*_):
            self.c.worker = Run(self.c)

        self.c.feedback.sending.side_effect = replace
        with self.assertRaises(InterruptedError):
            self.r.emit(self.speed, 9.9)
        self.motor.send.assert_not_called()

    def test_publisher_closes_while_feedback_is_checked(self):
        self.c.feedback.sending.side_effect = lambda *_: self.front.close()
        with self.assertRaises(FrontInterrupted):
            self.r.emit(self.speed, 9.9)
        self.assert_trip("unavailable", 0.0)
        self.assertIsNone(self.r.front_jpeg)

    def test_camera_replacement_cannot_validate_the_previous_command(self):
        def replace(*_):
            self.c.camera.proximity = Monitor()
            self.c.camera.proximity.publish(9.99, Reading("open"))

        self.c.feedback.sending.side_effect = replace
        with self.assertRaisesRegex(RuntimeError, "相机"):
            self.r.emit(self.speed, 9.9)
        self.assert_no_motion()
        self.motor.send.assert_called_once_with([0, 0, 0])

    def test_generation_change_during_feedback_blocks_translation(self):
        def reset(*_):
            self.c.feedback.track.generation += 1

        self.c.feedback.sending.side_effect = reset
        with self.assertRaisesRegex(RuntimeError, "里程"):
            self.r.emit(self.speed, 9.9)
        self.assert_no_motion()
        self.motor.send.assert_called_once_with([0, 0, 0])

    def test_tick_uses_dispatch_time_not_beginning_of_tick(self):
        self.r.last_twist = self.speed
        self.now = 10.16
        self.front.publish(10.06, Reading("open"))
        self.r.control_tick(10.0)
        self.motor.send.assert_not_called()
        self.now = 10.40
        self.r.control_tick(10.30)
        self.assert_trip("stale", 10.06)

    def test_same_version_retired_worker_neither_moves_nor_brakes(self):
        self.c.worker = None
        with self.assertRaises(InterruptedError):
            self.r.emit(self.speed, 9.9)
        self.c.worker = Run(self.c)
        self.r.brake()
        self.motor.send.assert_not_called()
        self.c.feedback.sending.assert_not_called()

    def test_owner_change_during_map_query_prevents_dispatch(self):
        def replace(*_):
            self.c.owner = "other"
            return ("floor",) * 3

        self.scan.sectors.side_effect = replace
        with self.assertRaises(InterruptedError):
            self.r.emit(self.speed, 9.9)
        self.assert_no_motion()
        self.c.feedback.sending.assert_not_called()

    def test_expiry_while_sampling_map_never_begins_a_command(self):
        def advance(*_):
            self.now = 10.15
            return ("floor",) * 3

        self.scan.sectors.side_effect = advance
        with self.assertRaises(StalePrediction):
            self.r.emit(self.speed, 9.9, deadline=10.14)
        self.assert_no_motion()
        self.c.feedback.sending.assert_not_called()

    def test_heartbeat_loss_during_feedback_brakes_before_dispatch(self):
        def wait(*_):
            self.now = 10.31
            self.front.publish(10.28, Reading("open"))

        self.c.feedback.sending.side_effect = wait
        with self.assertRaisesRegex(RuntimeError, "监护"):
            self.r.emit(self.speed, 9.9)
        self.assert_no_motion()
        self.motor.send.assert_called_once_with([0, 0, 0])
