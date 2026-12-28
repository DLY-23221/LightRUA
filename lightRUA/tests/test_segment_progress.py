"""Progress evidence must come from one visual support at a time."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import harness
from segment_runtime import SegmentProgress, _track_pixel
from trail import Pose


class SegmentEvidence(unittest.TestCase):
    def setUp(self):
        self.progress = SegmentProgress()
        self.records = []
        self.ctx = NS(
            c=NS(feedback=NS(track=NS(generation=0))),
            j=NS(index=0, current={"kind": "go", "goal": "goal"}),
            goal_estimate=NS(progress=lambda key: None),
            monitor=harness.Monitor(),
            window=harness.ObservationWindow(),
            recovery_history=NS(survey=lambda *args: False),
            record=lambda kind, **kw: self.records.append(kw),
            brake=Mock(),
            watch_guide=None,
            scan_axis=None,
            short_forward=lambda: False,
            sent=True,
            growth=None,
            box_flow=None,
        )

    def test_tracked_extent_requires_three_matches_and_current_exposure(self):
        r = self.ctx
        r.growth = NS(metric_views=[(1,)], last=(192, 108, 30), lost=False)
        r.box_flow = b = NS(box=(180, 60, 24, 65), count=2, stamp=1, lost=False)
        self.assertEqual(_track_pixel(r, 1), ((500, 500), 30, "visual_growth"))
        b.count = 3
        self.assertEqual(_track_pixel(r, 1), ((500, 579), 65, "box_flow"))
        b.lost = True
        self.assertEqual(_track_pixel(r, 1)[2], "visual_growth")
        self.assertEqual(_track_pixel(r, 2), (None, None, None))

    def test_switches_reset_range_bearing_and_pacing_but_not_odometry(self):
        r = self.ctx
        r.monitor.command(0, 0.5, 4)
        r.growth = g = NS(metric_views=[], last=(192, 108, 30), lost=False)
        r.box_flow = b = NS(box=(180, 60, 24, 90), count=3, stamp=None, lost=False)
        for i in range(6):
            t = i * 0.4
            g.metric_views.append((t,))
            if 3 <= i <= 4:
                b.stamp = t
            self.progress.observe(r, {"stop": False}, t, Pose(i * 0.25, 0, 0))
            if i in (3, 5):
                self.assertEqual(len(r.window.rays), 1)
                self.assertEqual(len(r.monitor.visual.rows), 1)
                self.assertIsNone(
                    r.monitor.direction(r.monitor.key, t, Pose(i * 0.25, 0, 0))
                )
                self.assertTrue(self.records[-1]["track_changed"])
        self.assertEqual(r.window.observer(r.monitor.key), (1.25, 0))
        for row in self.records:
            self.assertIsNone(row["distance_m"])
            self.assertEqual(row["state"], "uncertain")
        self.assertEqual(r.monitor.approach_factor(2, 0), 1)
        self.assertEqual(r.monitor.travel, 1.25)
        self.assertEqual(r.monitor.demand(2), 0.5)
        r.brake.assert_not_called()

    def test_switches_cannot_mask_a_real_stall(self):
        m = self.ctx.monitor
        for i in range(10):
            m.observe(
                0,
                i * 0.35,
                Pose(0, 0, 0),
                0.4,
                None,
                (500, 600),
                height=30,
                track_source="box_flow" if i % 2 else "visual_growth",
            )
        self.assertEqual(m.review(True), "stalled")

    def test_bearing_only_observation_breaks_triangulation_and_scale(self):
        r = self.ctx
        r.box_flow = b = NS(box=(180, 60, 24, 65), count=3, stamp=0, lost=False)
        self.progress.observe(r, {"stop": False}, 0, Pose(0, 0, 0))
        b.stamp = 0.3
        self.progress.observe(r, {"stop": False}, 0.3, Pose(0.25, 0, 0))
        pred = {"stop": False, "opos": [500, 730]}
        self.progress.observe(r, pred, 0.6, Pose(0.5, 0, 0))
        self.assertFalse(r.window.rays)
        self.assertEqual(self.records[-1]["track_source"], "opos")
        self.assertEqual(self.records[-1]["state"], "uncertain")
        b.stamp = 0.9
        self.progress.observe(r, pred, 0.9, Pose(0.75, 0, 0))
        self.assertEqual(len(r.window.rays), 1)
        self.assertEqual(len(r.monitor.visual.rows), 1)
        self.assertEqual(self.records[-1]["track_source"], "box_flow")
        self.assertIsNone(self.records[-1]["distance_m"])
