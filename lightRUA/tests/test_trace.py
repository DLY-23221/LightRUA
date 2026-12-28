import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import adapters
from live import Live, Run
from planner import Journey, Places


class TraceTests(unittest.TestCase):
    def test_carrier_drop_is_recorded_even_if_sdk_stop_also_fails(self):
        c = Live(":memory:", enabled=True)
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        c.motor = MagicMock()
        c.motor.close.side_effect = RuntimeError("StopMove failed")
        with patch("live.link_up", return_value=False):
            c.tick()
        self.assertFalse(c.active or c.authorized)
        events = c.db.events(c.site, r.trail.id)
        self.assertIn("链路", events[-1]["message"])
        self.assertIn("停车无法确认", events[-1]["message"])
        self.assertEqual(events[-2]["kind"], "link_down")
        self.assertTrue(c.fault)

    def test_cloud_error_records_type_without_request_secrets(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = c.worker = Run(c)
        with patch("live.decide", side_effect=TimeoutError("secret")):
            with self.assertRaises(TimeoutError):
                r.ask_once("observe", {}, [])
        c.finish("已停止")
        events = c.db.events(r.site, r.trail.id)
        self.assertNotIn("secret", repr(events))
        self.assertEqual(
            next(e for e in events if e["kind"] == "cloud")["error"], "TimeoutError"
        )

    def test_reopen_trace_matches_site_and_raw_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.db"
            c = Live(path)
            c.active = c.driving = True
            c.text = "走到椅子"
            r = c.worker = Run(c)
            r.j = Journey([dict(kind="go", goal="椅子")], None)
            nav = MagicMock()
            photo = adapters.sample()
            p = dict(
                speed=[0.45, 0, 0.1],
                stop=False,
                ms=290,
                waypoints=[[0.15 * i, 0, 0] for i in range(1, 11)],
            )
            nav.step.side_effect = [p, p, p, dict(stop=True, speed=[0, 0, 0])]
            with (
                patch.object(c.engines, "open", return_value=nav),
                patch.object(r, "wait_authorization"),
                patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
                patch.object(r, "emit"),
                patch(
                    "live.decide",
                    return_value=dict(action="navigate", instruction="Go"),
                ),
            ):
                r.ask_once("observe", {}, [photo])
                r.segment("vlnce", "Go")
                c.finish("现场结束")
            c.close()
            db = Places(path)
            self.addCleanup(db.close)
            self.assertIn(
                "run_events",
                [a[0] for a in db.db.execute("select name from sqlite_master")],
            )
            events = db.events(r.site, r.trail.id)
            self.assertEqual(
                [
                    e["prediction"]["waypoints"]
                    for e in events
                    if e["kind"] == "prediction" and not e["prediction"]["stop"]
                ],
                [p["waypoints"]] * 3,
            )
            self.assertEqual(
                [e["answer"]["action"] for e in events if e["kind"] == "cloud"],
                ["navigate"],
            )
            self.assertEqual(events[-1]["message"], "现场结束")
            self.assertFalse(db.events("其他", r.trail.id))
            db.clear(r.site)
            self.assertFalse(db.events(r.site, r.trail.id))

    @patch("live.link_up", new=lambda: True)
    def test_tick_stops_even_if_inference_has_not_returned(self):
        from trail import Guide, Mark, Pose

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        c.last_beat = time.monotonic()
        c.camera.put(c.last_beat, adapters.sample())
        c.motor = MagicMock()
        r = c.worker = Run(c)
        r.watch_guide = Guide([Mark(9, Pose(1, 0, 0), None), Mark(8, Pose(0, 0, 0), 1)])
        c.feedback.track.rows.append(dict(t=c.last_beat, x=0.69, y=0, yaw=0, mode=3))
        with patch.object(c.feedback, "guard"):
            c.tick()
            self.assertTrue(r.route_hit)
            c.motor.send.assert_called_once_with([0, 0, 0])
            self.assertTrue(c.active)
            self.assertIn("终点候选", c.status)
