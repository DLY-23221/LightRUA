"""Reproduce camera motion across a turn and same-category landmark substitution."""

import math
import unittest

import cv2
import numpy as np
import instance
import navigation
from trail import Pose


def pic(x, h=12):
    im = np.full((216, 384, 3), 155, np.uint8)
    im[93 : 93 + h, x - 4 : x + 4] = (15, 18, 205)
    im[92 + h // 2 : 95 + h // 2, x - 4 : x + 4] = (5, 5, 105)
    return cv2.imencode(".png", im)[1].tobytes()


class Turn(unittest.TestCase):
    def test_colored_body_stays_locked_when_robot_yaws_away(self):
        w = instance.Growth.start(pic(194, 8), 505, 468)
        for n, h in enumerate([10, 13, 16, 18, 21]):
            self.assertFalse(w.update(0.4 * n, pic(194, h)))
        self.assertFalse(w.update(2, pic(216, 26), shift=24))
        self.assertFalse(w.lost)
        self.assertTrue(w.update(2.4, pic(228, 42), shift=12))

    def test_wrong_direction_and_lost_track_are_not_reseeded(self):
        w = instance.Growth.start(pic(194, 8), 505, 468)
        w.update(0.4, pic(194, 10))
        w.update(0.8, pic(218, 12), shift=-24)
        self.assertTrue(w.lost)
        w.update(1.2, pic(194, 12), shift=24)
        self.assertTrue(w.lost)

    def test_box_shift_still_needs_reversible_feature_matches(self):
        tile = np.random.default_rng(2).integers(0, 240, (50, 30), dtype=np.uint8)

        def shot(x, patch):
            g = np.zeros((216, 384), np.uint8) + 155
            g[60:110, x : x + 30] = patch
            return cv2.imencode(".png", g)[1].tobytes()

        for patch, match in [(tile, True), (np.flipud(tile), False)]:
            w = instance.BoxFlow(shot(100, tile), [100, 60, 30, 50])
            w.update(0.4, shot(100, tile))
            center = w.update(0.8, shot(148, patch), shift=46)
            self.assertEqual(not w.lost, match)
            if match:
                self.assertAlmostEqual(center, 163, delta=1)

    def test_paired_odometry_only(self):
        a = Pose(0, 0, math.pi - 0.1)
        b = Pose(0.2, 0, -math.pi + 0.1)
        frames = [(0, 2, 1.0, a, None), (0, 2, 1.4, b, None)]
        self.assertGreater(instance.turn_shift(frames, 0, 2, 1.0, 1.4), 20)
        for step, epoch, t in [(1, 2, 1.0), (0, 3, 1.0), (0, 2, 0.9)]:
            self.assertEqual(instance.turn_shift(frames, step, epoch, t, 1.4), 0)


class Anchor(unittest.TestCase):
    def test_specific_reference_cannot_be_supplied_by_goal_or_scene_only(self):
        goal = "前往右前方白色大门旁的红色灭火器附近"
        check = navigation.reference_conflict
        wrong = dict(
            target_identity="木色立柱旁，红色箱体前的红色灭火器",
            evidence="旁边有红箱，远处有玻璃门",
            scene="白色大门",
            goal_en="by the white door",
            target_consistent=True,
            target_visible=True,
            semantic=True,
            action="arrived",
        )
        self.assertTrue(check(goal, wrong))
        for identity in [
            "白门旁的红色瓶体",
            "白色双开门左下方的灭火器",
            "白色大门边地面上的红色灭火器",
        ]:
            self.assertFalse(check(goal, dict(wrong, target_identity=identity)))
        self.assertTrue(check(goal, dict(wrong, target_identity="黑色门边的灭火器")))
        self.assertFalse(check("前往右前方的灭火器", wrong))
        self.assertTrue(
            check("去蓝色立柱左侧的椅子", dict(wrong, target_identity="木桌旁的椅子"))
        )
        self.assertFalse(check("前往绿植立柱的绿植跟前", wrong))


class Guard(unittest.TestCase):
    def setUp(self):
        import test_field_map

        f = self.f = test_field_map.Field()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = f.r

    def test_wrong_landmark_is_rejected_before_cloud_can_vote_it_in(self):
        from unittest.mock import patch

        r = self.r
        r.j.current["goal"] = "前往白色大门旁的红色灭火器附近"
        r.sent = True
        r.stops = 1
        self.f.c.feedback.track.rows.append(dict(t=10, x=2, y=0, yaw=0))
        wrong = dict(
            action="arrived",
            semantic=True,
            scene="远处有白门",
            instruction="Stop.",
            match=0,
            target_identity="木柱旁红色箱体前的灭火器",
            target_x=653,
            base_y=800,
            target_consistent=True,
            target_visible=True,
            proximity="near",
            evidence="木柱旁红箱",
            goal_en="the extinguisher beside the white door",
            aim_x=653,
        )
        with (
            patch.object(r, "frame", return_value=(10, self.f.pic)),
            patch.object(r, "ask", return_value=wrong) as ask,
        ):
            obs, _, _ = r.observe(None)
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(obs["action"], "ambiguous")
        self.assertFalse(obs["target_visible"])
        self.assertFalse(r.executive.landmark.identity)
        self.assertIsNone(r.endpoint_pending)
        self.assertFalse(r.j.done)

    def test_loss_after_sustained_growth_requests_a_view_not_a_visit(self):
        r = self.r
        r.watch_visual = r.sent = True
        r.growth = instance.Growth.start(pic(194, 8), 505, 468)
        r.growth_origin = Pose(0, 0, 0)
        for n, h in enumerate([9, 10, 11, 13, 15, 17, 20, 22, 24]):
            p = Pose(0.35 * n, 0, 0)
            stamp = 0.4 * n
            r.approach_frames.append((0, 0, stamp, p, None))
            self.assertFalse(r.check_growth(stamp, pic(194, h)))
        last = stamp + 0.4
        r.approach_frames.append((0, 0, last, Pose(3, 0, 0.2), None))
        self.assertTrue(r.check_growth(last, pic(32, 8)))
        self.assertTrue(r.growth.lost)
        self.assertTrue(r.route_hit and r.approach_due)
        self.assertFalse(r.parked_goal())
        self.assertFalse(r.j.done)
