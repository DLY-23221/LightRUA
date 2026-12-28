import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from odometry import Track, pose


def row(i, x=0, y=0, angle=0, v=0):
    return dict(
        t=100 + i * 0.05,
        source=5000000000 + i * 50000000,
        pub=21,
        x=x,
        y=y,
        yaw=angle,
        speed=v,
        omega=0,
        mode=3,
        error=0,
    )


def stationary(track):
    for i in range(22):
        track.add(row(i))
    return track.view(101.05)


class TestTrack(unittest.TestCase):
    def setUp(self):
        self.tr = Track()

    def test_stale(self):
        self.assertTrue(stationary(self.tr)["still"])
        self.assertFalse(self.tr.view(101.4)["fresh"])
        self.assertFalse(self.tr.view(101.4)["still"])
        with self.assertRaises(ValueError):
            self.tr.begin(101.4)

    def test_quaternion(self):
        self.assertAlmostEqual(
            pose([math.sqrt(0.5), 0, 0, math.sqrt(0.5)]), math.pi / 2
        )
        for q in [[0] * 4, [math.nan, 0, 0, 0]]:
            with self.assertRaises(ValueError):
                pose(q)

    def test_bad(self):
        for kw in [
            dict(source=1),
            dict(t=103),
            dict(x=1),
            dict(speed=float("nan")),
            dict(pub=0),
            dict(pub=7),
            dict(error=32),
            dict(mode=1),
        ]:
            with self.subTest(kw=kw):
                tr = Track()
                stationary(tr)
                tr.begin(101.05)
                tr.add(row(22) | kw)
                self.assertFalse(tr.view(101.1)["fresh"])
                self.assertEqual(tr.phase, "failed")

    def test_duplicate(self):
        stationary(self.tr)
        self.tr.add(row(21) | dict(t=101.25))
        self.assertFalse(self.tr.view(101.3)["fresh"])

    def test_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Track(Path(tmp))
            stationary(t)
            t.begin(101.05)
            for i in range(22, 52):
                t.add(row(i, x=(i - 21) * 0.01, v=0.2))
            self.assertEqual(t.phase, "moving")
            self.assertFalse(t.view(102.55)["cycle"])
            for i in range(52, 80):
                t.add(row(i, x=0.3))
            self.assertEqual(t.phase, "stopped")
            self.assertAlmostEqual(t.view(103.95)["forward"], 0.3)
            self.assertTrue(t.view(103.95)["cycle"])
            self.assertTrue(list(Path(tmp).glob("*.json")))

    def test_no_motion(self):
        stationary(self.tr)
        self.tr.begin(101.05)
        for i in range(22, 65):
            self.tr.add(row(i))
        self.assertNotEqual(self.tr.phase, "stopped")
        self.assertFalse(self.tr.view(103.2)["cycle"])

    def test_wrapped(self):
        for i in range(25):
            self.tr.add(row(i, angle=math.pi - 0.001))
        self.tr.begin(101.2)
        self.tr.add(row(25, x=-0.01, angle=-math.pi + 0.001))
        v = self.tr.view(101.25)
        self.assertAlmostEqual(v["forward"], 0.01, places=5)
        self.assertAlmostEqual(v["turn"], math.degrees(0.002), places=3)


class TestGuard(unittest.TestCase):
    @patch("live.link_up", new=lambda: True)
    def test_motor_requires_fresh(self):
        import time
        from unittest.mock import patch

        import adapters
        from live import Live

        c = Live(":memory:", True)
        self.addCleanup(c.close)
        c.camera.put(time.monotonic(), adapters.sample())
        with patch("live.Run.start"):
            with self.assertRaisesRegex(ValueError, "里程"):
                c.command("drive", "x", "向前")

    def test_offline_abort(self):
        import time
        from unittest.mock import MagicMock

        import adapters
        from live import Live

        c = Live(":memory:", True)
        self.addCleanup(c.close)
        c.camera.put(time.monotonic(), adapters.sample())
        m = MagicMock()
        c.motor = m
        c.driving = c.active = True
        c.tick()
        self.assertFalse(c.active)
        m.close.assert_called_once()

    def test_trial_timeout(self):
        t = Track()
        stationary(t)
        t.begin(101.05)
        t.check(101.5)
        self.assertEqual(t.phase, "failed")

    def test_mode_disallow(self):
        t = Track()
        for i in range(25):
            t.add(row(i) | dict(mode=2))
        self.assertFalse(t.ready(101.21))

    def test_feedback_at_requested_pace(self):
        import threading

        from feedback import Feedback

        f = Feedback(threading.RLock())
        stationary(f.track)
        f.trip = f.track.generation
        f.sending(101.06, [0.458, 0, 0])
        f.track.add(row(22, v=0.48))
        f.guard(101.11)
        f.track.add(row(23, v=1.5) | dict(omega=1.6))
        f.guard(101.16)

    def test_feedback_fault(self):
        import threading

        from feedback import Feedback

        f = Feedback(threading.RLock())
        stationary(f.track)
        f.trip = f.track.generation
        f.sending(101.06, [0.1, 0, 0])
        f.stopped_command()
        with self.assertRaisesRegex(ValueError, "停车"):
            f.begin_drive()
        f.track.fail("数据异常")
        with self.assertRaises(RuntimeError):
            f.sending(101.07, [0.1, 0, 0])
        with self.assertRaises(RuntimeError):
            f.check(f.expected_stop + 3.1)


class Acceptance(unittest.TestCase):
    @patch("live.link_up", new=lambda: True)
    def test_late_feedback_allows_new_task_but_never_replays(self):
        from unittest.mock import MagicMock, patch

        import adapters
        from live import Live, Run

        c = Live(":memory:", enabled=True)
        self.addCleanup(c.close)
        f = c.feedback
        stationary(f.track)
        c.active = c.driving = c.authorized = c.run_ready = True
        r = c.worker = Run(c)
        motor = c.motor = MagicMock()
        motor.fault = "Move failed rc=3104"
        motor.close.side_effect = RuntimeError("StopMove failed")
        motor.proc.poll.return_value = 1
        old = c.version
        f.trip = f.track.generation
        f.sending(101.06, [0.45, 0, 0])
        with patch("time.monotonic", return_value=101.4):
            c.tick()
        with patch("time.monotonic", return_value=105):
            c.tick()
        self.assertTrue(c.fault)
        self.assertFalse(c.active or c.authorized)
        for i in range(501, 521):
            f.track.add(row(i, v=0.1))
        with patch("time.monotonic", return_value=126.01):
            c.tick()
        self.assertTrue(c.fault)
        for i in range(521, 540):
            f.track.add(row(i))
        with patch("time.monotonic", return_value=126.96):
            c.tick()
            self.assertFalse(c.fault)
            self.assertIn("已恢复静止", c.status)
            self.assertFalse(c.active or c.authorized or c.run_ready)
            self.assertIsNone(c.motor)
            last = c.db.events(c.site, r.trail.id)[-1]
            self.assertEqual(last["kind"], "finish")
            self.assertIn("3104", last["initial_message"])
            self.assertIn("恢复静止", last["message"])
            self.assertIn("中断", last["message"])
            self.assertEqual(f.track.phase, "failed")
            c.command(
                "authorize", "a", version=old, pulse=5, sent_ms=int(time.time() * 1000)
            )
            self.assertFalse(c.authorized)
            c.camera.put(126.95, adapters.sample())
            with patch("live.Run.start"), patch("live.Motor") as factory:
                c.command("drive", "a", "新的指令")
                self.assertTrue(c.active)
                self.assertFalse(c.authorized)
                factory.assert_not_called()
        motor.send.assert_not_called()

    def test_filter(self):
        from live import trial_speed

        self.assertEqual(trial_speed([0.23, 0.01, 0.03]), [0.10, 0.0, 0.0])
        for bad in [[0.1, 0.1, 0], [-0.1, 0.0, 0], [0, 0, 1.2], [0.1, 0, 0.4]]:
            with self.assertRaises(RuntimeError):
                trial_speed(bad)

    def test_hardware_gate(self):
        from live import Live

        c = Live(":memory:")
        self.addCleanup(c.close)
        with self.assertRaises(ValueError):
            c.command("trial", "tab")
        c = Live(":memory:", trial_only=True)
        self.addCleanup(c.close)
        self.assertFalse(c.enabled)
        with self.assertRaises(ValueError):
            c.command("drive", "tab", "向前")
        with self.assertRaises(ValueError):
            c.command("trial", "tab")

    def test_supervised_log(self):
        import threading
        from unittest.mock import patch

        from feedback import Feedback

        with tempfile.TemporaryDirectory() as tmp:
            f = Feedback(threading.RLock(), Path(tmp))
            stationary(f.track)
            with patch("time.monotonic", return_value=101.05):
                f.begin_drive()
            f.sending(101.06, [0.08, 0.06, 0])
            f.sending(101.07, [0.04, 0, 0])
            for i in range(22, 38):
                f.track.add(row(i, x=(i - 21) * 0.008, v=0.16))
            with patch("time.monotonic", return_value=101.86):
                f.stopped_command()
            for i in range(38, 60):
                f.track.add(row(i, x=0.128))
            f.check(102.99)
            self.assertIsNone(f.expected_stop)
            self.assertEqual(f.track.phase, "stopped")
            self.assertEqual(f.track.record["kind"], "sdk")
            self.assertTrue(f.track.record["stop_requested"])
            self.assertAlmostEqual(f.snapshot()["peak_request"], 0.1)
            self.assertAlmostEqual(f.snapshot()["peak_speed"], 0.16)

    def test_deadline(self):
        from unittest.mock import MagicMock

        from motor_bridge import Watchdog

        sport = MagicMock()
        sport.Move.return_value = sport.StopMove.return_value = 0
        w = Watchdog(sport)
        w.apply(10, [0.1, 0, 0], 10.05, 10.15)
        w.expire(10.16)
        sport.StopMove.assert_called_once()
        w.apply(10.12, [0.1, 0, 0], 10.17, 10.15)
        sport.Move.assert_called_once()

    def test_trial_preflight_needs_consecutive_fresh_frames(self):
        import time
        from unittest.mock import MagicMock

        from live import Live, Run

        c = Live(":memory:", trial_only=True)
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = Run(c)
        now = time.monotonic()
        r.frame = MagicMock(
            side_effect=[(now + i * 0.01, bytes([i])) for i in [0, 0, 1, 2, 3, 4, 5, 6]]
        )
        straight = dict(stop=False, speed=[0.45, 0, 0.01])
        yaw = dict(stop=False, speed=[0.004, 0.001, 0.945])
        nav = MagicMock()
        nav.step.side_effect = [
            yaw,
            straight,
            straight,
            yaw,
            straight,
            straight,
            straight,
        ]
        self.assertEqual(r.trial_preflight(nav)[1], bytes([6]))
        self.assertEqual(nav.step.call_count, 7)
        r.frame = lambda: (time.monotonic(), b"frame")
        nav.step.side_effect = [straight, dict(stop=True)]
        self.assertIsNone(r.trial_preflight(nav))
        nav.step.side_effect = [yaw] * 8
        with self.assertRaisesRegex(RuntimeError, "预检"):
            r.trial_preflight(nav)
        self.assertFalse(c.run_ready)
        self.assertIsNone(c.motor)

    @patch("live.link_up", new=lambda: True)
    def test_trial_session(self):
        import time
        from unittest.mock import MagicMock, patch

        import adapters
        from live import Live

        c = Live(":memory:", trial_only=True)
        self.addCleanup(c.close)
        now = time.monotonic()
        c.camera.put(now, adapters.sample())
        for i in range(20):
            c.feedback.track.add(row(i) | dict(t=now - 0.95 + i * 0.05))
        nav = MagicMock()
        frame = adapters.sample()
        c.camera.latest = lambda: (time.monotonic(), frame)
        nav.step.side_effect = (
            [dict(stop=False, speed=[0.004, 0, 0.945])] * 2
            + [dict(stop=False, speed=[0.23, 0, 0], ms=120)] * 4
            + [dict(stop=True)]
        )
        with (
            patch.object(c.engines, "open", return_value=nav),
            patch("live.Motor") as m,
            patch("live.decide") as decide,
        ):
            c.command("trial", "a")
            for _ in range(30):
                if "等待点击" in c.status:
                    break
                time.sleep(0.005)
            m.assert_not_called()
            self.assertTrue(c.run_ready)
            worker = c.worker
            c.command(
                "authorize",
                "a",
                version=c.version,
                pulse=1,
                sent_ms=int(time.time() * 1000),
            )
            worker.join(1)
            self.assertFalse(worker.is_alive())
            decide.assert_not_called()
            self.assertFalse(c.active)
            self.assertEqual(
                m.return_value.send.call_args_list[0].args[0], [0.1, 0.0, 0.0]
            )
            self.assertEqual(m.return_value.send.call_args_list[-1].args[0], [0, 0, 0])
            m.return_value.close.assert_called_once()
            self.assertIsNotNone(c.feedback.expected_stop)
            self.assertEqual(c.feedback.snapshot()["peak_request"], 0.1)
            self.assertTrue(any("已确认启动" in msg for msg in c.log))

    def test_precheck_rejects_early_authorize(self):
        from live import Live

        c = Live(":memory:", trial_only=True)
        self.addCleanup(c.close)
        c.active = c.driving = True
        c.owner = "a"
        c.command(
            "authorize",
            "a",
            version=c.version,
            pulse=1,
            sent_ms=int(time.time() * 1000),
        )
        self.assertFalse(c.authorized)

    def test_one_click_lease(self):
        import time
        from unittest.mock import patch

        import adapters
        from live import Live

        c = Live(":memory:", trial_only=True)
        self.addCleanup(c.close)
        c.camera.put(time.monotonic(), adapters.sample())
        c.active = c.driving = c.run_ready = True
        c.owner = "user"
        c.last_seen = time.monotonic()
        c.command(
            "heartbeat",
            "user",
            version=c.version,
            pulse=1,
            sent_ms=int(time.time() * 1000),
        )
        self.assertFalse(c.authorized)
        c.command(
            "authorize",
            "user",
            version=c.version,
            pulse=2,
            sent_ms=int(time.time() * 1000),
        )
        self.assertTrue(c.authorized)
        c.last_beat -= 1
        with patch.object(c.feedback, "guard"):
            c.tick()
        self.assertFalse(c.active)
