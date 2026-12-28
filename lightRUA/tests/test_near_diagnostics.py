"""Simulated camera and motor only. Capture sensor ages at the decision, before logging."""

import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

import near_field
import test_recovery_plan
from live import MissionDeferred
from near_field import Reading, Monitor


class Timing(unittest.TestCase):
    def setUp(self):
        self.monitor = Monitor()
        self.addCleanup(self.monitor.close)

    def test_absent_camera_and_model_initialization_error_do_not_invent_ages(self):
        m = self.monitor
        timing = m.read(2.0).timing
        self.assertIsNone(timing["camera_age_ms"])
        self.assertIsNone(timing["front_age_ms"])
        self.assertIsNone(timing["inference_ms"])
        self.assertIsNone(timing["last_submit_at"])
        m.publish(2, Reading("model_error", "ValueError"))
        self.assertEqual(m.read(2.1).level, "model_error")
        for now in (2.1, 2.8):
            self.assertIsNone(m.read(now).timing["front_age_ms"])
            self.assertIsNone(m.read(now).timing["inference_ms"])

    def test_sample_is_bound_to_rejected_frame_not_a_later_result(self):
        m = self.monitor
        m.publish(10, Reading("open"))
        self.assertEqual(m.read(10.319).level, "open")
        stale = m.read(10.321)
        m.publish(10.32, Reading("open"))
        self.assertEqual(stale.level, "stale")
        self.assertEqual(stale.timing["front_age_ms"], 321)
        self.assertIsNone(stale.timing["camera_age_ms"])
        self.assertIsNone(stale.timing["inference_ms"])

    def test_worker_times_pending_latest_frame_and_prior_result_separately(self):
        m = self.monitor
        clock = [10.05]
        busy = threading.Event()
        release = threading.Event()

        def fake_infer(_, jpeg):
            if jpeg == b"second":
                busy.set()
                release.wait(timeout=2)
            else:
                clock[0] = 10.16
            return Reading("open")

        with (
            patch.object(near_field, "time") as source,
            patch.object(near_field, "engine", return_value=None),
            patch.object(near_field, "infer", side_effect=fake_infer),
        ):
            source.monotonic.side_effect = lambda: clock[0]
            m.submit(10, b"first")
            clock[0] = 10.08
            t = threading.Thread(target=m._run, daemon=True)
            t.start()
            try:
                limit = time.monotonic() + 2
                while m.read(10.16).level != "open" and time.monotonic() < limit:
                    time.sleep(0.001)
                self.assertEqual(m.read(10.16).level, "open")
                clock[0] = 10.22
                m.submit(10.21, b"second")
                self.assertTrue(busy.wait(timeout=2))
                clock[0] = 10.32
                m.submit(10.31, b"private-camera-data")
                sample = m.read(10.331)
                self.assertEqual(sample.level, "stale")
                self.assertNotIn(
                    "private-camera-data", json.dumps(sample.timing, allow_nan=False)
                )
                self.assertEqual(sample.timing["camera_age_ms"], 21)
                self.assertEqual(sample.timing["front_age_ms"], 331)
                self.assertEqual(sample.timing["inference_ms"], 80)
                self.assertEqual(sample.timing["queue_ms"], 30)
                self.assertEqual(sample.timing["last_submit_at"], 10.32)
                self.assertEqual(sample.timing["inflight_ms"], 111)
            finally:
                m.close()
                release.set()
                t.join(timeout=2)
                self.assertFalse(t.is_alive())


class StaleBrake(unittest.TestCase):
    def test_stale_after_dispatch_brakes_and_never_auto_resumes(self):
        fixture = test_recovery_plan.Recovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        c, r = fixture.c, fixture.r
        c.owner = "tab"
        monitor = c.camera.proximity = Monitor()
        self.addCleanup(monitor.close)
        now = c.last_beat = time.monotonic()
        c.feedback.sending = Mock()
        with patch.object(c, "motor", Mock(ready=True, moving=False)) as motor:
            monitor.publish(now - 0.162, Reading("open"))
            r.emit([0.4, 0, 0], now)
            motor.moving = True
            monitor.publish(now + 0.238, Reading("open"))
            monitor.submit(now + 0.52, b"private-camera-data")
            r.control_tick(now + 0.569)
            event = next(e for e in r.pending if e["kind"] == "front_brake")
            self.assertEqual(event["level"], "stale")
            self.assertEqual(event["timing"]["camera_age_ms"], 49)
            self.assertEqual(event["timing"]["front_age_ms"], 331)
            self.assertNotIn("private-camera-data", json.dumps(event, allow_nan=False))
            self.assertFalse(any(motor.send.call_args.args[0]))
            monitor.publish(now + 0.57, Reading("open"))
            r.control_tick(now + 0.60)
            with self.assertRaises(MissionDeferred):
                r.check()
            self.assertEqual(motor.send.call_count, 2)
