"""Observation-only replay of dropout in the LightNav target pixel stream."""

import unittest

from harness import Monitor
from trail import Pose


class ScanBearing(unittest.TestCase):
    key = (0, 6, "doorway")

    def test_field_replay_dec_26_170953(self):
        # Consecutive progress_check + prediction.stamp pairs from the field journal.
        # Times are relative to the first exposure. Keep no photos or session ids.
        rows = [
            (0.000, -1.255, 3.814, -1.695, [726, 406], 0),
            (0.501, -1.281, 3.645, -1.741, None, 0.449),
            (0.801, -1.309, 3.479, -1.796, [686, 406], 0.449),
            (1.305, -1.402, 3.182, -1.877, None, 0.44),
            (1.605, -1.462, 3.019, -1.899, None, 0.44),
        ]
        monitor = Monitor()
        bearings = []
        for stamp, x, y, yaw, px, requested in rows:
            pose = Pose(x, y, yaw)
            status = monitor.observe(self.key, stamp, pose, requested, None, px)
            self.assertIsNone(status["distance_m"])
            self.assertEqual(
                status["range_evidence"], "short_track" if px else "no_pixel"
            )
            self.assertEqual(status["state"], "uncertain")
            self.assertIsNone(monitor.review(bool(px)))
            bearings.append(monitor.direction(self.key, stamp, pose))
            self.assertIsNone(monitor.direction((0, 7, "doorway"), stamp, pose))
        self.assertEqual(bearings[:2], [None, None])
        self.assertAlmostEqual(bearings[2], -18.6, places=1)
        self.assertAlmostEqual(bearings[3], -14.0, places=1)
        self.assertIsNone(bearings[4])  # first sighting now over 75 cm away


    def test_do_not_bridge_tracks_conflicts_or_multiple_misses(self):
        def query(
            *, source=None, misses=1, dt=0.25, yaw=0, latest=(710, 400), height=None
        ):
            m = Monitor()
            origin = Pose(0, 0, 0)
            m.observe(self.key, 0, origin, 0, None, [700, 410], height=height)
            for i in range(misses):
                m.observe(self.key, (i + 1) * dt, origin, 0, None, None, source=source)
            now = (misses + 1) * dt
            p = Pose(0.1, 0, yaw)
            m.observe(self.key, now, p, 0, None, latest)
            return m.direction(self.key, now, p)

        self.assertAlmostEqual(query(), -21)
        self.assertAlmostEqual(query(misses=0), -21)
        for case in [
            dict(source="conflict"),
            dict(misses=2),
            dict(dt=0.6),
            dict(yaw=0.5),
            dict(latest=(710, 800)),
            dict(height=35),
        ]:
            with self.subTest(**case):
                self.assertIsNone(query(**case))


if __name__ == "__main__":
    unittest.main()
