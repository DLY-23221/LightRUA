"""Offline regressions for visual approach, home bearings and feedback contention."""

import math
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import instance
import test_home_navigation
import test_parked_goal
from test_odometry import row
from feedback import Feedback
from navigation import Landmark
from planner import route_instruction
from trail import Pose


class InstanceReview(unittest.TestCase):
    def test_label_divides_hue_not_body(self):
        def photo(label):
            im = np.full((216, 384, 3), 155, np.uint8)
            im[95:119, 190:200] = (15, 15, 210)
            im[102:112, 187:203] = label
            return cv2.imencode(".png", im)[1].tobytes()

        for label, lost in [((0, 210, 230), False), ((155, 155, 155), True)]:
            g = instance.Growth((195, 107, 12, 0))
            g.last = (195, 119, 24, 0)
            with patch.object(g, "projected_center", return_value=(195, 107)):
                g.update(1, photo(label))
            self.assertEqual(g.lost, lost)
            if not lost:
                self.assertEqual(g.last[2], 24)
                self.assertLessEqual(abs(g.last[3]), 2)

    def test_displaced_arrival_cannot_replace_original_ray(self):
        lock = Landmark()
        lock.last_ray = (Pose(0, 0, 0), 0, 5)
        obs = dict(
            action="arrived",
            target_x=500,
            target_visible=True,
            target_consistent=True,
            proximity="near",
        )
        self.assertIsNotNone(lock.conflict(obs, Pose(10, 6, -1.8), 5))
        self.assertIsNone(lock.conflict(obs, Pose(6, 0.5, -1.8), 5))
        self.assertIsNone(lock.conflict(obs, Pose(10, 6, -1.8), 6))

    def test_box_review_requires_current_aligned_object_twice(self):
        f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.j.current["goal"] = "前往立柱旁边的展架跟前"
        img = np.random.default_rng(11).integers(0, 256, (216, 384, 3), dtype=np.uint8)
        jpg = cv2.imencode(".jpg", img)[1].tobytes()
        box = r.box_flow = instance.BoxFlow(jpg, [140, 24, 54, 111])
        box.initial_height = 37
        box.initial_bottom = 110
        box.count = 16
        box.near = True
        box.stamp = time.monotonic()
        r.growth_origin = Pose(1, 0, 0)
        r.park_goal("box_flow")
        self.assertTrue(r.scale_review(r.j.current["goal"], f.pose))
        self.assertFalse(r.scale_review("穿过展架附近", f.pose))
        self.assertFalse(r.scale_review("到距离展架 1 米的地方", f.pose))
        self.assertFalse(box.supports_stop(jpg, 700, 620))
        self.assertFalse(box.supports_stop(f.pic, 435, 620))
        calls = []

        def ask(name, ctx, images):
            self.assertTrue(ctx["identity_only"])
            calls.append(name)
            return dict(same_visible=True, target_x=435, base_y=620, evidence="same")

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), jpg)),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("move")),
        ):
            r.execute()
        # Both exposures remain mandatory. The second uses registration of
        # the same textured patch instead of another model call.
        self.assertEqual(calls, ["inspect_endpoint"])
        events = f.c.db.events(f.c.site, r.trail.id)
        checks = [e for e in events if e["kind"] == "endpoint_check"]
        self.assertEqual(len(checks), 2)
        self.assertGreater(checks[1]["stamp"], checks[0]["stamp"])
        self.assertTrue(all(e["near_same"] for e in checks))
        self.assertEqual(sum(e["kind"] == "endpoint_continuity" for e in events), 1)
        self.assertTrue(r.j.done)


class Home(unittest.TestCase):
    def setUp(self):
        f = self.f = test_home_navigation.HomeNavigation()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.observe()
        self.r = f.r
        self.g = f.r.trail.active

    def test_oblique_bearing_updates_during_navigation(self):
        hint = self.g.refresh(Pose(1, 1, math.radians(-85)))
        self.assertIn("right", route_instruction(hint))
        self.assertNotIn("slightly", route_instruction(hint))

    def test_lost_bearing_after_progress_retargets_home_once(self):
        r, g = self.r, self.g
        self.assertFalse(g.travel(Pose(2, 0, math.pi)))
        self.assertTrue(g.travel(Pose(2, 0.7, 1.55)))
        self.f.pose(2, 0.7, 1.55)
        with (
            patch.object(r, "await_stop"),
            patch.object(r, "frame_after", return_value=(1, self.f.pic)),
        ):
            self.assertTrue(r.replan_route(0, "偏航"))
            self.assertIs(r.trail.active, g)
            self.assertFalse(g.replan)
            self.assertEqual(r.j.index, 2)
            self.assertFalse(r.grid.excluded.any())
            g.replan = True
            r.replan_route(0, "再次偏航")
            self.assertFalse(r.trail.active is g and not g.replan)

    def test_known_block_still_forces_map_replan(self):
        r, g = self.r, self.g
        g.travel(Pose(2, 0, math.pi))
        g.replan = True
        self.f.pose(2, 0.7, 1.55)
        x, y = r.grid.cell((1, 0.35))
        r.grid.obstacles[y, x] = 1
        with (
            patch.object(r, "await_stop"),
            patch.object(r, "frame_after", return_value=(1, self.f.pic)),
        ):
            r.replan_route(0, "受阻")
        self.assertTrue(g.replan)


class FeedbackDelay(unittest.TestCase):
    def test_fresh_contiguous_samples_are_drained_before_age_check(self):
        f = Feedback(threading.RLock())
        f.proc = object()
        f.track.add(row(0))
        for i in range(1, 7):
            f.pending.append((f.proc, row(i)))
        f.check(100.31)
        self.assertEqual(f.track.generation, 0)
        self.assertEqual(len(f.track.rows), 7)
        f.check(100.55)
        self.assertEqual(f.track.fault, "里程断流")
        self.assertGreaterEqual(f.track.fault_age_ms, 240)

    def test_old_reader_and_real_gaps_do_not_cross_sessions(self):
        f = Feedback(threading.RLock())
        f.proc = object()
        f.track.add(row(0))
        for i in range(1, 6):
            f.pending.append((object(), row(i)))
        f.pending.append((f.proc, row(6)))
        f.check(100.31)
        self.assertEqual(f.track.generation, 1)
        self.assertFalse(f.track.rows)


class Handoff(unittest.TestCase):
    def test_missing_target_uses_explicit_sector_once(self):
        import test_departure

        f = test_departure.StationExit()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        ex = r.executive
        ex.enter(0, f.steps[0])
        ex.landmark.arrival_ray = (f.pose, f.pose.yaw, f.gen)
        r.j.index = 1
        ex.enter(1, r.j.current)
        ex.departure = f.pose, f.gen
        with patch.object(r, "map_hint", return_value=None):
            self.assertIsNone(r.look_direction(f.pose, f.gen))
            for direction, sign in (("右前方", -1), ("左前方", 1)):
                r.j.current["goal"] = f"前往{direction}白门旁的展架"
                self.assertEqual(
                    r.look_direction(f.pose, f.gen), (sign * 35, "instruction")
                )
            ex.look_attempts = 1
            self.assertIsNone(r.look_direction(f.pose, f.gen))

    def test_recover_pivot_from_continuous_samples_only(self):
        import test_navigation_stage

        f = test_navigation_stage.Dispatch()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.observe()
        r = f.r
        r.watch_guide = r.trail.active
        track = f.c.feedback.track
        track.rows.extend(
            dict(t=1 + 0.05 * i, x=3, y=-0.05 * i, yaw=math.pi) for i in range(1, 5)
        )
        track.route_tail.extend(track.rows)
        self.assertFalse(r.check_route())
        self.assertFalse(r.grid_deviation)
        self.assertTrue(r.grid.permits(Pose(3, -0.2, math.pi)))
