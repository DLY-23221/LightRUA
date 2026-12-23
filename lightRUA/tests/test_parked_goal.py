"""Regression for a tiny goal that grew rapidly, left view and was replaced by a wall fixture."""

import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import adapters
import instance
import route_memory
from atlas import Transform
from live import Live, Run
from planner import Journey
from trail import Pose


def picture(h, x=205, color=(210, 50, 12)):
    im = np.full((216, 384, 3), 145, np.uint8)
    im[100 : 100 + h, x - h // 5 : x + h // 5 + 1] = color
    return cv2.imencode(".jpg", im)[1].tobytes()


class Near(unittest.TestCase):
    def test_stopped_turn_holds_missing_map_only_for_near_observation(self):
        a = Pose(2, 1, 0)
        b = Pose(2.03, 1, -0.5)
        old = {"a": Transform(), "b": Transform(0.2, 0.2)}
        new = {"a": Transform(0.02, 0.03)}
        join = route_memory.turn_fixes
        self.assertEqual(join(old, new, a, b).get("b"), old["b"])
        for bad in ({}, {"a": Transform(1, 0)}, {"d": Transform()}):
            self.assertEqual(join(old, bad, a, b), bad)
        self.assertEqual(join(old, new, a, Pose(2.5, 1, -0.5)), new)
        self.assertEqual(join(old, new, a, a), new)
        self.assertEqual(len(new), 1)

    def test_precontact_at_approach_not_after_crossing(self):
        w = route_memory.Approach((7.206, -4.777), Pose(2.73, -2.51, -0.51))
        self.assertFalse(w.update(Pose(5.34, -4.11, -0.58)))
        self.assertTrue(w.update(Pose(6.0, -4.55, -0.60)))
        self.assertTrue(w.close)

    def test_generic_scale_growth_before_inference_without_any_map(self):
        tracker = instance.Growth.start(picture(10), 534, 510)
        self.assertIsNotNone(tracker)
        for i, h in enumerate([10, 12, 14, 17, 20, 24, 28]):
            self.assertFalse(tracker.update(i * 0.4, picture(h)))
        self.assertTrue(tracker.update(2.8, picture(36)))

    def test_distractor_or_camera_gap_cannot_reseed(self):
        self.assertIsNone(instance.Growth.start(picture(10, 310), 800, 500))
        self.assertIsNone(instance.Growth.start(picture(10), 130, 500))
        for img, stamp in (
            (picture(10, 100), 0.4),
            (picture(10), 2),
            (picture(12, color=(10, 200, 25)), 0.4),
        ):
            t = instance.Growth.start(picture(10), 534, 510)
            t.update(0, picture(10))
            self.assertFalse(t.update(stamp, img))
            for i, h in enumerate((11, 13, 16, 19, 23, 28, 36)):
                self.assertFalse(t.update(stamp + (i + 1) * 0.4, picture(h)))

    def test_wall_fixture_inconsistent_with_floor_base(self):
        from navigation import Landmark

        lock = Landmark()
        obs = dict(
            action="navigate",
            target_visible=True,
            target_identity="blue stand",
            target_x=532,
            base_y=1000,
            target_box=[521, 138, 543, 192],
        )
        self.assertTrue(lock.conflict(obs, None, 0))
        self.assertIsNone(lock.conflict(dict(obs, base_y=191), None, 0))


class Parked(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = c.worker = Run(c)
        self.pic = adapters.sample()
        start = c.db.save(c.site, "start", self.pic)
        self.goal = dict(kind="go", goal="前往蓝色展架附近")
        r.j = Journey([self.goal], start)
        r.here = start
        r.executive.enter(0, self.goal)
        r.executive.landmark.identity = "蓝色展架"
        r.executive.landmark.photo = self.pic
        r.executive.translation_requested = r.sent = True
        r.trail.bind(c.feedback.track.generation)
        r.executive.departure = (Pose(0, 0, 0), r.trail.generation)
        self.pose = Pose(4, 0, 0)
        self.track = c.feedback.track
        self.track.rows.append(dict(t=time.monotonic(), **vars(self.pose)))
        r.executive.landmark.last_ray = (Pose(0, 0, 0), 0, r.trail.generation)

    def test_scale_hit_brakes_and_cannot_send_next_prediction(self):
        r = self.r
        r.growth = instance.Growth.start(picture(10), 534, 510)
        r.watch_visual = True
        r.plan = {"pending": 1}
        for i, h in enumerate([10, 12, 14, 17, 20, 24, 28, 36]):
            if r.check_growth(i * 0.4, picture(h)):
                break
        self.assertTrue(r.approach_due and r.route_hit)
        self.assertIsNone(r.plan)
        self.assertTrue(r.parked_goal())
        self.assertTrue(r.check_route())
        self.assertFalse(r.j.done)

    def run_review(self, verdict, source="test", base=712):
        r = self.r
        r.park_goal(source)

        self.queries = []
        self.identity_checks = []

        def ask(name, ctx, images):
            self.queries.append(name)
            self.assertEqual(len(images), 1)
            self.assertEqual(
                ctx["required_appearance"], self.r.executive.landmark.identity
            )
            if name == "inspect_endpoint":
                if ctx.get("identity_only"):
                    self.identity_checks.append(name)
                    return dict(
                        same_visible=True,
                        target_x=520,
                        base_y=base,
                        evidence="蓝色展架",
                    )
                return dict(
                    near_same=True, target_x=520, base_y=base, evidence="蓝色展架在近前"
                )
            self.assertEqual(name, "inspect_arrival")
            return dict(proximity=verdict, evidence="独立观察")

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=self.pose),
            patch.object(self.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("restarted motion")),
            patch.object(r, "execute_turn", side_effect=AssertionError("pivot")),
            patch.object(r, "recover_plan", side_effect=AssertionError("replan")),
        ):
            return r.execute()

    def test_two_fresh_proofs_complete_original_goal(self):
        self.run_review("near")
        self.assertTrue(self.r.j.done)
        self.assertTrue(
            any(
                e["kind"] == "verified"
                for e in self.c.db.events(self.c.site, self.r.trail.id)
            )
        )

    def test_disagreement_never_restarts_motion_or_credits_goal(self):
        result = self.run_review("absent")
        self.assertIn("未完成", result)
        self.assertFalse(self.r.j.done)
        self.assertTrue(self.r.parked_goal())
        self.assertTrue(Run(self.c, self.r).parked_goal())

    def prepare_close(self, offset=1.1):
        self.r.approach_watch = route_memory.Approach((4 + offset, 0), Pose(0, 0, 0))
        self.r.growth = instance.Growth.start(picture(10), 534, 510)
        for i, h in enumerate([10, 12, 14, 17, 20, 24, 28, 36]):
            self.r.growth.update(i * 0.4, picture(h))
        self.pic = picture(46)

    def test_corroborated_range_still_requires_two_independent_identity_checks(self):
        self.prepare_close()
        self.run_review("distant")
        self.assertEqual(self.queries, ["inspect_endpoint", "inspect_endpoint"])
        self.assertEqual(self.identity_checks, self.queries)
        self.assertTrue(self.r.j.done)

    def test_false_near_from_far_position_has_no_local_confirmation(self):
        self.prepare_close(3.2)
        self.run_review("distant")
        self.assertIn("inspect_arrival", self.queries)
        self.assertFalse(self.r.j.done)

    def test_disappeared_instance_does_not_supply_range(self):
        self.prepare_close()
        self.pic = picture(10, x=40)
        self.run_review("absent")
        self.assertFalse(self.r.j.done)

    def test_resume_does_not_unlock_drive(self):
        self.r.park_goal("test")
        r = Run(self.c, self.r)
        self.c.last_beat = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "核验"):
            r.emit([0.1, 0, 0], time.monotonic())

    def tracked_stop(self):
        # A high-texture landmark tracked continuously to the braking frame.
        im = np.full((216, 384), 140, np.uint8)
        im[57:157, 170:230] = np.random.default_rng(9).integers(0, 240, (100, 60))
        self.pic = cv2.imencode(".jpg", im)[1].tobytes()
        flow = self.r.box_flow = instance.BoxFlow(self.pic, (170, 57, 60, 100))
        flow.initial_height = 40
        for i in range(5):
            flow.update(time.monotonic() - 2 + i * 0.35, self.pic)
        self.assertTrue(flow.near)

    def test_lost_or_stale_box_cannot_skip_independent_review(self):
        self.tracked_stop()
        self.r.box_flow.stamp -= 30
        self.run_review("absent", "box_flow")
        self.assertIn("inspect_arrival", self.queries)
        self.assertFalse(self.r.j.done)

    def test_changed_box_cannot_supply_range(self):
        self.tracked_stop()
        self.pic = picture(10, x=40)
        self.run_review("absent", "box_flow")
        self.assertIn("inspect_arrival", self.queries)
        self.assertFalse(self.r.j.done)

    def test_parked_box_and_category_cannot_replace_cloud_checks(self):
        self.tracked_stop()
        self.c.use_world = True
        self.r.j.current["goal"] = "前往椅子附近"
        lock = self.r.executive.landmark
        lock.identity = lock.goal_en = "chair"
        hit = dict(label="chair", x=521, box=[443, 264, 599, 727], score=0.87)
        with (
            patch("vocabulary.observe", return_value={-1: hit}),
            patch.object(self.r, "ask_once", side_effect=AssertionError("cloud")),
        ):
            self.run_review("near", "box_flow")
        self.assertTrue(self.r.j.done)
        self.assertEqual(
            self.queries, ["inspect_endpoint", "inspect_arrival", "inspect_endpoint"]
        )
