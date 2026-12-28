"""No motion. Reproduce post-brake sensor histories using exposure time."""

import threading
import unittest
from collections import deque
from types import SimpleNamespace

import near_field
from near_field import Monitor, Reading


class Samples(unittest.TestCase):
    def setUp(self):
        self.m = Monitor()
        self.addCleanup(self.m.close)

    def opened(self, *stamps):
        for stamp in stamps:
            self.m.publish(stamp, Reading("open"))

    def test_read_or_pending_camera_frame_cannot_manufacture_samples(self):
        m = self.m
        self.opened(10, 10, 10.1, 10.05, 10.1)
        m.submit(10.2, b"pending")
        for _ in range(5):
            m.read(10.23)
            self.assertFalse(m.clear_samples(9, 10.23))
        self.opened(10.2)
        samples = m.clear_samples(9, 10.23)
        self.assertEqual([r.stamp for r in samples], [10, 10.1, 10.2])
        self.assertEqual([r.sequence for r in samples], [1, 2, 3])
        self.assertFalse(m.clear_samples(10, 10.23))
        self.assertFalse(m.clear_samples(9, 10.33))
        self.assertFalse(m.clear_samples(9, 10.18))

    def test_slow_and_stop_reset_count_including_stop_hysteresis(self):
        m = self.m
        self.opened(1, 1.05)
        m.publish(1.1, Reading("slow"))
        self.opened(1.15, 1.2)
        self.assertFalse(m.clear_samples(0, 1.21))
        m.publish(1.25, Reading("stop"))
        self.opened(1.37, 1.46, 1.55)
        self.assertFalse(m.clear_samples(1.25, 1.56, since=1.25))
        self.opened(1.65)
        self.assertTrue(m.clear_samples(1.25, 1.67, since=1.25))
        m.close()
        self.assertFalse(m.clear_samples(1.25, 1.67, since=1.25))

    def test_invalid_during_hold_is_not_a_recoverable_stop(self):
        for level in ("model_error", "invalid", "stale", "unavailable"):
            with self.subTest(level=level):
                m = Monitor()
                self.addCleanup(m.close)
                m.publish(1, Reading("stop"))
                m.publish(1.1, Reading(level))
                self.assertEqual(m.read(1.12).level, level)
                for t in (1.25, 1.35, 1.45):
                    m.publish(t, Reading("open"))
                self.assertTrue(m.clear_samples(1, 1.49))
                self.assertFalse(m.clear_samples(1, 1.49, since=1))

    def test_unpolled_gap_and_new_monitor_have_no_prior_coverage(self):
        self.m.publish(1, Reading("stop"))
        self.opened(1.4, 1.5, 1.6)
        self.assertFalse(self.m.clear_samples(1, 1.62, since=1))
        other = Monitor()
        self.addCleanup(other.close)
        for t in (1.4, 1.5, 1.6):
            other.publish(t, Reading("open"))
        self.assertFalse(other.clear_samples(1, 1.62, since=1))

    def test_stale_read_breaks_coverage_even_if_later_frames_catch_up(self):
        m = self.m
        m.publish(1, Reading("stop"))
        self.assertEqual(m.read(1.35).level, "stale")
        self.opened(1.29, 1.4, 1.5)
        self.assertFalse(m.clear_samples(1, 1.53, since=1))
        m.publish(1.6, Reading("stop"))
        self.opened(1.81, 1.91, 2.01)
        self.assertTrue(m.clear_samples(1.6, 2.04, since=1.6))

    def test_inference_delay_can_break_coverage_between_nearby_exposures(self):
        m = self.m
        m.publish(1, Reading("stop"))
        m.publish(1.25, Reading("open"), ready_at=1.34)
        self.opened(1.4, 1.5)
        self.assertTrue(m.clear_samples(1, 1.55))
        self.assertFalse(m.clear_samples(1, 1.55, since=1))

    def test_only_exact_jpeg_from_existing_camera_buffer(self):
        frames = deque([(1, b"one"), (2, b"two")], maxlen=2)
        camera = SimpleNamespace(lock=threading.Lock(), frames=frames)
        self.assertEqual(near_field.stop_jpeg(camera, 1), b"one")
        self.assertIsNone(near_field.stop_jpeg(camera, 1.001))
        frames.append((3, b"three"))
        self.assertIsNone(near_field.stop_jpeg(camera, 1))
        self.assertIsNone(near_field.stop_jpeg(None, 3))
