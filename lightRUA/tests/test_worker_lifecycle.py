"""Clock, camera and controller races. All device and model inputs are fakes."""

import io
import threading
import time
import unittest
from unittest.mock import Mock, patch

from live import Run, Live
from near_field import Monitor, Reading
from server import FeedbackClock
from streams import Camera, Engines


class SensorLifetime(unittest.TestCase):
    def test_stream_exit_revokes_proximity_before_reaping_process(self):
        camera = Camera()
        camera.proc = source = Mock(stdout=io.BytesIO())
        camera.proximity = depth = Monitor()
        self.addCleanup(depth.close)
        depth.publish(1, Reading("open"))
        observed = []

        def reap(proc):
            observed.append((camera.proc, depth.closed))
            # Simulate a result arriving while the SDK process is being reaped.
            depth.publish(1.2, Reading("open"))

        with patch("streams.terminate", side_effect=reap):
            camera.read(source)
        self.assertEqual(depth.read(1.21).level, "unavailable")
        self.assertEqual(observed, [(None, True)])
        self.assertFalse(camera.frames)

    def test_old_camera_exit_cannot_close_new_monitor(self):
        camera = Camera()
        camera.proc = Mock()
        camera.proximity = depth = Monitor()
        self.addCleanup(depth.close)
        old = Mock(stdout=io.BytesIO())
        with patch("streams.terminate") as reap:
            camera.read(old)
        self.assertFalse(depth.closed)
        reap.assert_not_called()

    def test_cancelled_navigator_is_closed_after_handshake(self):
        engines = Engines()
        nav = Mock()
        active = threading.Event()
        active.set()

        def login(task):
            active.clear()
            return nav

        with (
            patch("streams.Navigator", side_effect=login),
            patch("streams.subprocess.Popen") as start,
        ):
            with self.assertRaisesRegex(RuntimeError, "已取消"):
                engines.open("vlnce", active.is_set)
        nav.close.assert_called_once()
        start.assert_not_called()

    def test_cancelled_request_does_not_launch_an_engine(self):
        engines = Engines()
        active = threading.Event()
        active.set()

        def login(task):
            active.clear()
            raise ConnectionRefusedError()

        with (
            patch("streams.Navigator", side_effect=login),
            patch("streams.subprocess.Popen") as start,
        ):
            with self.assertRaisesRegex(RuntimeError, "已取消"):
                engines.open("vlnce", active.is_set)
        start.assert_not_called()


class Authority(unittest.TestCase):
    def setUp(self):
        self.live = c = Live(":memory:", enabled=True)
        self.addCleanup(c.close)
        c.owner = "tab"
        c.last_beat = time.monotonic()
        c.active = c.driving = c.authorized = True
        c.worker = self.make_run()

    def make_run(self):
        r = Run(self.live)
        for resource in (r.tree, r.tools, r.route_vision, r.prefetch):
            self.addCleanup(resource.close)
        return r

    def test_retired_tick_cannot_clear_new_prediction_or_brake(self):
        c, old = self.live, self.live.worker
        c.finish("task taken over")
        c.active = c.driving = c.authorized = True
        c.worker = self.make_run()
        c.worker.telemetry.pred = {"next": True}
        old.last_twist = [0.2, 0, 0]
        old.plan = {"prior": True}
        with (
            patch.object(c, "motor", Mock(moving=True)) as motor,
            patch.object(old, "front_reading", return_value=Reading("stop")) as sensor,
        ):
            old.control_tick(time.monotonic())
            old.brake()
            sensor.assert_not_called()
            motor.send.assert_not_called()
            self.assertEqual(c.worker.telemetry.pred, {"next": True})
            self.assertIsNone(old.plan)

    def test_clock_never_releases_owner_before_processing_tick_exception(self):
        c = self.live
        clock = FeedbackClock(c)
        events = []

        class ObservedLock:
            def __init__(self):
                self.depth = 0

            def __enter__(self):
                self.depth += 1

            def __exit__(self, *_):
                self.depth -= 1
                if not self.depth:
                    events.append("release")

        lock = ObservedLock()

        def tick():
            with lock:
                events.append("tick")
                clock.closed.set()
                raise ValueError("synthetic tick failure")

        with (
            patch.object(c, "lock", lock),
            patch.object(c, "tick", side_effect=tick),
            patch.object(c, "finish", side_effect=lambda why: events.append("finish")),
        ):
            clock.run()
        self.assertEqual(events, ["tick", "finish", "release"])
