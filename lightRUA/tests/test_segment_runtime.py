"""Exercise the real segment boundary with an in-memory console and a fake engine."""

import time
import unittest
from unittest.mock import MagicMock, patch

import adapters
from live import Live, Run, StalePrediction
from planner import Journey


class SegmentLifetime(unittest.TestCase):
    def setUp(self):
        self.console = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.run_leg = r = Run(c)
        self.goal = dict(
            kind="go", goal="find a door", native_instruction="Walk to the door."
        )
        r.j = Journey([self.goal], 1)
        r.executive.enter(0, r.j.current)
        image = adapters.sample()
        self.nav = nav = MagicMock()
        moving = dict(stop=False, speed=[0.25, 0, 0])
        nav.step.side_effect = [moving] * 3 + [dict(stop=True, speed=[0, 0, 0])]
        self.enterContext(patch.object(r, "wait_authorization"))
        self.enterContext(patch.object(c.engines, "open", return_value=nav))
        self.enterContext(
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), image))
        )
        self.send = self.enterContext(patch.object(r, "emit"))

    def test_late_frame_is_not_a_dispatched_native_leg(self):
        self.send.side_effect = StalePrediction("late")
        self.run_leg.segment("vlnce", self.goal["native_instruction"])
        self.send.assert_called_once()
        self.assertEqual(self.run_leg.telemetry.skipped, 1)
        self.assertFalse(self.run_leg.j.current.get("dispatched"))

    def test_native_dispatch_acknowledged_after_emit(self):
        self.send.side_effect = lambda speed, *a, **kw: speed
        self.run_leg.segment("vlnce", self.goal["native_instruction"])
        self.send.assert_called_once()
        self.assertTrue(self.run_leg.j.current["dispatched"])

    def test_failed_report_flush_still_closes_engine(self):
        with (
            patch.object(self.run_leg, "flush", side_effect=OSError("disk")),
            self.assertRaisesRegex(OSError, "disk"),
        ):
            self.run_leg.segment("vlnce", self.goal["native_instruction"])
        self.nav.close.assert_called_once()
        self.assertIsNone(self.run_leg.plan)

    def test_aborted_open_does_not_copy_previous_route_hit_or_supersede_report(self):
        r = self.run_leg
        token = r.bind_step()
        previous = r.handoff.end(token, True, True, {}, "uncertain", 2, [])
        r.route_hit = True
        r.reference = adapters.sample()
        with patch("live.different", return_value=True):
            r.segment("vlnce", self.goal["native_instruction"])
        self.assertIs(r.handoff.report, previous)
        self.assertFalse(r.route_hit)
        self.send.assert_not_called()
        self.nav.step.assert_not_called()
        self.nav.close.assert_called_once()
        events = self.console.db.events(r.site, r.trail.id)
        end = next(e for e in events if e["kind"] == "segment_end")
        self.assertFalse(end["activated"])
        self.assertFalse(end["route_hit"])
