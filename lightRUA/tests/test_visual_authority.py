"""Boundary regressions with mocked identity answers, no robot or network."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

import instance
from skill_tree import SkillTree
from task_graph import solve
from trail import Pose


def image(x=211, h=8, extra=False):
    im = np.full((216, 384, 3), 160, np.uint8)
    im[103 : 103 + h, x - 3 : x + 3] = (200, 40, 10)
    if extra:
        im[103 : 103 + h, x + 6 : x + 12] = (200, 40, 10)
    return cv2.imencode(".png", im)[1].tobytes()


class Recovery(unittest.TestCase):
    def test_one_step_cannot_load_planner_under_control_lock(self):
        tree = SkillTree()
        self.addCleanup(tree.close)
        with patch("task_graph._solve", side_effect=AssertionError("heavy solver")):
            self.assertEqual(
                tree.choose(0, recovery=["scan_left", "retreat"], allowed=["retreat"]),
                "retreat",
            )
            self.assertIsNone(solve({"known"}, "viewpoint", ["retreat"]))
            self.assertIsNone(tree.choose(0, recovery=["scan_left"], allowed=[]))
            self.assertEqual(solve({"viewpoint"}, "viewpoint", ["retreat"]), [])


class LostBase(unittest.TestCase):
    def watch(self):
        return instance.EdgeWatch.start(image(), 550, Pose(0, 0, 0))

    def test_reject_competing_seed_or_no_bearing(self):
        self.assertIsNone(
            instance.EdgeWatch.start(image(extra=True), 550, Pose(0, 0, 0))
        )
        self.assertIsNone(instance.EdgeWatch.start(image(), 0, Pose(0, 0, 0)))

    def test_pan_or_short_glimpse_is_not_enough(self):
        w = self.watch()
        for i in range(4):
            self.assertIsNone(w.update(i * 0.4, image(260, 21), Pose(0, 0, 0.22)))
        self.assertIsNone(w.update(3, image(260, 21), Pose(1.7, 0, 0.22)))

    def test_motion_and_bearing_must_agree(self):
        for bad in (True, False):
            w = self.watch()
            for i in range(3):
                self.assertIsNone(
                    w.update(0.4 * i, image(214, 10), Pose(0.3 * i, 0, 0))
                )
            self.assertIsNone(w.update(1.2, image(100, 7), Pose(1, 0, 1)))
            for i, h in enumerate([16, 18, 21]):
                angle = w.update(
                    1.6 + i * 0.4,
                    image(264 - i, h),
                    Pose(1.6 + i * 0.15, 0, -1 if bad else 0.22),
                )
            if bad:
                self.assertIsNone(angle)
            else:
                self.assertLess(angle, 0)


class Range(unittest.TestCase):
    def test_projection_needs_textured_match_and_visible_base(self):
        gray = np.zeros((216, 384), np.uint8) + 150
        gray[45:130, 157:203] = np.random.default_rng(2).integers(
            0, 190, (85, 46), dtype=np.uint8
        )
        gray[128:131, 157:203] = 15
        pic = cv2.imencode(".png", gray)[1].tobytes()
        box = instance.BoxFlow(pic, [170, 72, 20, 65])
        box.box = np.array([157, 35, 46, 145])
        box.count = 12
        box.stamp = 2
        box.near = True
        self.assertFalse(box.nearby(2))
        proof = box.stop_projection(pic, 2)
        self.assertTrue(proof.agrees(470, 607))
        self.assertFalse(proof.agrees(680, 607))
        self.assertFalse(proof.agrees(470, 840))
        self.assertIsNone(box.stop_projection(pic, 6))
        self.assertIsNone(box.stop_projection(image(), 2))
        box.lost = True
        self.assertIsNone(box.stop_projection(pic, 2))


class Controller(unittest.TestCase):
    def setUp(self):
        import test_parked_goal

        f = self.f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = r = f.r
        r.visual_leg = r.watch_visual = True

    def test_edge_is_an_observation_only_once(self):
        r = self.r
        r.hint_pose = Pose(0, 0, 0)
        r.reference = image()
        obs = dict(
            target_x=550,
            base_y=0,
            target_visible=True,
            target_consistent=True,
            proximity="distant",
        )
        r.prepare_approach(obs)
        self.assertIsNotNone(r.edge_watch)
        p = Pose(1.6, 0, 0.22)
        with patch("live.paired_pose", return_value=p):
            for i, h in enumerate([16, 18, 21]):
                hit = r.check_growth(0.4 * i, image(264 - i, h))
                self.assertEqual(hit, i == 2)
            self.assertTrue(r.approach_due and r.route_hit)
            self.assertFalse(r.parked_goal())
            with (
                patch.object(r, "await_stop"),
                patch.object(r, "frame", return_value=(2, image())),
                patch.object(r, "frame_after", return_value=(3, image())),
                patch.object(self.f.track, "view", return_value=dict(still=True)),
                patch.object(r.tools, "call") as call,
            ):
                r.observe_approach()
                call.assert_called_once_with("turn_relative", -18)
        self.assertFalse(r.j.done)
        r.prepare_approach(obs)
        self.assertIsNone(r.edge_watch)

    def test_edge_drift_cancels_turn(self):
        r = self.r
        r.edge_view = (0, r.trail.generation, Pose(1.5, 0, 0), -0.3)
        with (
            patch.object(r, "await_stop"),
            patch.object(r, "frame", return_value=(2, image())),
            patch.object(r, "frame_after", return_value=(3, image())),
            patch("live.paired_pose", return_value=Pose(2.5, 0, 0)),
            patch.object(r.tools, "call") as call,
        ):
            r.observe_approach()
            call.assert_not_called()

    def test_projection_only_asks_identity_and_requires_both_matches(self):
        self.review(720, False)

    def test_projection_accepts_aligned_views(self):
        self.review(468, True)

    def test_missing_geometry_cannot_be_replaced_by_another_cloud_answer(self):
        self.review(468, False, lose=True)

    def review(self, second_x, expected, lose=False):
        import time

        r = self.r
        gray = np.full((216, 384), 150, np.uint8)
        gray[45:130, 157:203] = np.random.default_rng(2).integers(
            0, 190, (85, 46), dtype=np.uint8
        )
        gray[128:131, 157:203] = 15
        pic = cv2.imencode(".png", gray)[1].tobytes()
        b = r.box_flow = instance.BoxFlow(pic, [157, 35, 46, 145])
        b.initial_height = 65
        b.count = 12
        b.stamp = time.monotonic() - 2
        b.near = True
        r.growth_origin = Pose(2, 0, 0)
        r.park_goal("box_flow")
        calls = []

        def ask(name, ctx, images):
            self.assertTrue(ctx["identity_only"])
            calls.append(name)
            if lose:
                b.lost = True
            return dict(
                same_visible=True,
                target_x=470 if len(calls) == 1 else second_x,
                base_y=600,
                evidence="展架",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), pic)),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=self.f.pose),
            patch.object(self.f.track, "view", return_value=dict(still=True)),
            patch.object(r, "segment", side_effect=AssertionError("move")),
        ):
            r.execute()
        self.assertEqual(r.j.done, expected)
        self.assertEqual(calls, ["inspect_endpoint"] * (1 if lose else 2))
        self.assertEqual(
            len(self.f.c.db.view(self.f.c.site)["nodes"]), 2 if expected else 1
        )


class Audit(unittest.TestCase):
    def test_identity_is_not_a_distance_vote_and_moves_end_a_review(self):
        from audit_qwen import review_stats

        def check(**answer):
            return dict(
                kind="cloud", tool="inspect_endpoint", answer=answer, step=1, ms=5
            )

        brake = dict(kind="near_brake", step=1)
        events = [
            brake,
            check(near_same=True),
            check(same_visible=False),
            dict(kind="request", step=1),
            check(near_same=False),
            brake,
            check(near_same=True),
            check(near_same=False),
            brake,
            check(near_same=True),
            dict(check(near_same=False), step=2),
        ]
        result = review_stats(events)
        self.assertEqual(result["identity_only"], 1)
        self.assertEqual(result["repeated"], 1)
        self.assertEqual(result["mixed"], 1)
        self.assertEqual(result["api_ms"], 35)
