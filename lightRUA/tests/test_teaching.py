import json
import struct
import time
import unittest
from unittest.mock import patch

import adapters
from live import Live
from teaching import Teaching, decode, paired


class TeachingTests(unittest.TestCase):
    def test_remote_format(self):
        raw = struct.pack("<2sH5f16x", b"\x55\x51", 4, 0, 0.5, 0, 0, -0.25)
        self.assertEqual(decode(raw), dict(keys=4, lx=0, rx=0.5, ry=0, aux=0, ly=-0.25))
        for bad in [
            b"",
            bytes(40),
            raw[:4] + struct.pack("<f", float("nan")) + raw[8:],
        ]:
            self.assertIsNone(decode(bad))

    def test_timestamp(self):
        self.assertIsNone(paired(1, [dict(t=0.8)]))
        self.assertEqual(paired(1, [dict(t=0.94), dict(t=1.01)])["t"], 1.01)

    def test_no_drive_or_stale_training(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        t = time.monotonic()
        c.camera.put(t, adapters.sample())
        c.feedback.track.rows.append(dict(t=t, x=1, y=2, yaw=0, imu={}, mode=3))
        with patch.object(Teaching, "listen"):
            c.command("teach_start", "a", text="前往立柱")
        self.assertIsNone(c.motor)
        self.assertTrue(c.teach.active)
        with self.assertRaises(ValueError):
            c.command("drive", "a", text="go")
        with self.assertRaises(ValueError):
            c.command("teach_end", "b")
        t = time.monotonic()
        c.camera.put(t, adapters.sample())
        c.teach.remote.append(dict(t=t, keys=0, lx=0, ly=0.35, rx=0, ry=0, aux=0))
        c.teach.sample(c.camera, c.feedback.track, t + 0.01)
        with self.assertRaisesRegex(ValueError, "松杆"):
            c.command("teach_near", "a")
        c.command("teach_visible", "a")
        self.assertEqual(c.teach.actions, 1)
        c.command("teach_undo", "a")
        self.assertEqual(c.teach.labels, 0)
        c.command("teach_visible", "a")
        c.teach.sample(c.camera, c.feedback.track, t + 0.01)
        c.command("teach_end", "a")
        self.assertFalse(c.teach.active)
        self.assertEqual(c.teach.count, 1)
        data, label = c.db.db.execute("select data,label from demo_frames").fetchone()
        self.assertEqual(label, "visible")
        self.assertEqual(json.loads(data)["remote"]["ly"], 0.35)
        c.db.clear(c.site)
        self.assertEqual(
            c.db.db.execute("select count(*) from demo_frames").fetchone()[0], 0
        )
        self.assertIsNone(c.motor)

    def test_two_stops_share_recording_and_undo_restores_leg(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        t = c.teach
        with patch.object(Teaching, "listen"):
            t.begin("a", "绿植→灭火器", c.feedback.track, time.monotonic())

        def sample(i, moving):
            now = time.monotonic()
            c.camera.put(now, adapters.sample())
            c.feedback.track.rows.append(
                dict(t=now, source=i, speed=0, omega=0, x=0, y=0, mode=3)
            )
            t.remote.append(
                dict(t=now, keys=0, lx=0, ly=0.5 if moving else 0, rx=0, source=i)
            )
            t.sample(c.camera, c.feedback.track, now)
            t.ready_near = not moving

        for i in range(1, 10):
            sample(i, i < 9)
        t.mark("near")
        self.assertEqual(t.snapshot("a").get("current_goal"), "灭火器")
        self.assertEqual(t.snapshot("a")["leg_actions"], 0)
        with self.assertRaises(ValueError):
            t.mark("near")
        t.mark("undo")
        self.assertEqual(t.snapshot("a")["current_goal"], "绿植")
        t.mark("near")
        for i in range(10, 19):
            sample(i, i < 18)
        t.mark("near")
        self.assertTrue(t.snapshot("a")["all_marked"])
        t.end("saved", True)
        self.assertEqual(
            c.db.db.execute(
                "select idx from demo_frames where label='near' order by idx"
            ).fetchall(),
            [(9,), (18,)],
        )
        self.assertEqual(t.snapshot("a")["goals"][0]["goal"], "绿植 → 灭火器")
        self.assertIsNone(c.motor)

    def test_explicit_sequence_words_and_arrow(self):
        from teaching import stations

        self.assertEqual(
            stations("绿植，然后灭火器，然后返回起点"), ["绿植", "灭火器", "返回起点"]
        )
        self.assertEqual(stations("绿植，沿平坦地面"), ["绿植，沿平坦地面"])
        with self.assertRaises(ValueError):
            stations("绿植 → → 返回")
