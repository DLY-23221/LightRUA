"""Plans and stopped reviews for ordered missions, with no robot or network."""

import time
import unittest
from unittest.mock import Mock, patch
from rua_runtime import MissionTools
from turns import compile_turns
import test_parked_goal


class Ordered(unittest.TestCase):
    def test_two_destinations_and_initial_bearing(self):
        for ending in ("出发朝向", "出发时的朝向", "出发方向"):
            text = (
                "前往绿植立柱，再到白色大门左侧的红色灭火器附近，最后返回起点并恢复"
                + ending
            )
            r = Mock(
                text=text,
                picture_ids=[],
                ask=Mock(side_effect=AssertionError("cloud plan")),
            )
            steps, local = MissionTools._invoke(Mock(run=r), "plan_mission", ({}, []))
            self.assertTrue(local)
            plan = compile_turns(text, steps)
            self.assertEqual([s["kind"] for s in plan], ["go", "go", "return", "face"])
            self.assertTrue(plan[-1]["initial"])
            self.assertIn("白色大门左侧的红色灭火器", plan[1]["goal"])

    def test_unpunctuated_sequence_keeps_two_stations(self):
        from planner import local_plan

        raw = local_plan("先去展台再到服务台最后返回起点并恢复出发方向")
        self.assertEqual([s["kind"] for s in raw], ["go", "go", "return"])

    def test_cloud_plan_explicit_sequence_and_reference(self):
        for original, target, expected in [
            ("请帮我去走廊，再到北门的蓝色椅子附近", "到北门的蓝色椅子附近", "go"),
            ("请帮我去走廊，再到刚才的蓝色椅子附近", "蓝色椅子", "revisit"),
            ("请帮我去走廊，再到走廊", "走廊", "revisit"),
            ("请帮我去走廊，再到北门的蓝色椅子附近", "椅子", "revisit"),
        ]:
            raw = [dict(kind="go", goal="走廊"), dict(kind="revisit", goal=target)]
            r = Mock(
                text=original, picture_ids=[], ask=Mock(return_value=dict(steps=raw))
            )
            steps, local = MissionTools._invoke(Mock(run=r), "plan_mission", ({}, []))
            self.assertFalse(local)
            self.assertEqual(steps[1]["kind"], expected)
            self.assertEqual(raw[1]["kind"], "revisit")

    def test_known_destination_keeps_explicit_binding(self):
        raw = [dict(kind="go", goal="走廊"), dict(kind="revisit", goal="北门")]
        r = Mock(
            text="帮我去走廊，再到北门",
            picture_ids=[],
            ask=Mock(return_value=dict(steps=raw)),
        )
        ctx = dict(known_places=[dict(id=3, name="北门")])
        steps, local = MissionTools._invoke(Mock(run=r), "plan_mission", (ctx, []))
        self.assertFalse(local)
        self.assertEqual(steps, raw)

    def test_station_change_needs_semantic_review(self):
        import boundary

        ctx = dict(
            current=dict(kind="go", goal="去椅子附近"),
            previous_place=42,
            left_previous=False,
            exit_landmark=dict(bearing_deg=28),
        )
        hit = dict(label="chair", x=550, box=[480, 350, 620, 520], score=0.85)
        self.assertIsNone(boundary.visible_start(ctx, hit))


class Stop(unittest.TestCase):
    def setUp(self):
        self.fixture = test_parked_goal.Parked()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def review(self, positive, shifted=False):
        f = self.fixture
        r = f.r
        r.stops = 1
        r.hint_pose = f.pose
        r.executive.seen_goal = True
        calls = []

        def ask(name, ctx, images):
            calls.append(name)
            if name == "observe":
                return dict(
                    action="arrived",
                    semantic=True,
                    proximity="near",
                    target_visible=True,
                    target_consistent=True,
                    target_identity="蓝色展架",
                    target_x=410,
                    base_y=980,
                    goal_en="blue stand",
                    match=0,
                    scene="展架",
                    instruction="Stop.",
                    evidence="近处",
                    aim_x=410,
                )
            self.assertEqual(name, "inspect_endpoint")
            self.assertTrue(ctx["current_only"])
            self.assertEqual(len(images), 1)
            self.assertEqual(ctx["required_appearance"], "蓝色展架")
            return dict(
                near_same=positive or shifted,
                target_x=800 if shifted else 400,
                base_y=925,
                evidence="新画面",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("moved")),
        ):
            r.execute()
        self.assertEqual(r.j.done, positive)
        return calls

    def test_combined_fresh_proximity_and_identity(self):
        self.assertEqual(self.review(True), ["observe", "inspect_endpoint"])

    def test_second_view_cannot_be_replaced_by_first(self):
        self.assertIn("inspect_endpoint", self.review(False))

    def test_second_view_of_a_different_candidate_is_not_accepted(self):
        self.assertIn("inspect_endpoint", self.review(False, shifted=True))


class FlowLoss(unittest.TestCase):
    def test_weakening_support_can_only_stop_a_growing_near_track(self):
        import cv2
        import numpy as np
        import instance

        jpeg = cv2.imencode(
            ".jpg",
            np.random.default_rng(6).integers(0, 255, (216, 384), dtype=np.uint8),
        )[1].tobytes()
        for initial, good, scale, brake in [
            (55, 25, 1.2, True),
            (95, 25, 1.2, False),
            (55, 11, 1.2, False),
            (55, 25, 0.95, False),
        ]:
            flow = instance.BoxFlow(jpeg, [106, 33, 60, 103])
            flow.initial_height = initial
            flow.count = 8
            matrix = np.array([[scale, 0.0, -35], [0.0, scale, -20]])
            support = np.zeros((60, 1), np.uint8)
            support[:good] = 1

            def track(old, new, pts, *args, **kwargs):
                ok = np.ones((len(pts), 1), np.uint8)
                ok[47:] = 0
                return pts, ok, None

            with (
                patch("instance.cv2.calcOpticalFlowPyrLK", side_effect=track),
                patch(
                    "instance.cv2.estimateAffinePartial2D",
                    return_value=(matrix, support[:47]),
                ),
            ):
                self.assertIsNone(flow.update(3, jpeg))
            self.assertTrue(flow.lost)
            self.assertEqual(flow.review_on_loss, brake)
            self.assertIsNone(flow.update(4, jpeg))


class Home(unittest.TestCase):
    def test_partial_home_support_goes_directly_to_semantic_review(self):
        from test_boundary_dispatch import BoundaryDispatch
        from unittest.mock import patch
        import math

        f = BoundaryDispatch()
        self.addCleanup(f.doCleanups)
        run, a = f.route(x=4.7, yaw=math.pi)
        guide = run.trail.select(run.j)
        guide.cursor = guide.target = len(guide.path) - 1
        run.sfm_cache["a", run.trail.points[0].id] = dict(inliers=20)
        with (
            patch.object(run, "register_route"),
            patch.object(run, "frame_after"),
            patch.object(
                run.c.db.spatial, "models", return_value=[("a", b"A"), ("b", b"B")]
            ),
            patch.object(run.c.feedback.track, "view", return_value={"still": True}),
            patch("relocalize.verify_home", return_value=1),
            patch.object(run, "ask", side_effect=InterruptedError("fallback")),
        ):
            with self.assertRaises(InterruptedError):
                run.observe(a)


class Pivot(unittest.TestCase):
    def test_station_change_after_turn_uses_qwen(self):
        from test_boundary_dispatch import BoundaryDispatch
        from trail import Pose

        f = BoundaryDispatch()
        self.addCleanup(f.doCleanups)
        r, _ = f.route(x=0, yaw=-0.21)
        r.j.steps[1] = dict(kind="go", goal="到门左侧的红色标记附近")
        r.executive.enter(1, r.j.current)
        lock = r.executive.landmark
        lock.identity = "门左侧红色标记"
        lock.photo = r.frame()[1]
        r.rotated = True
        with (
            patch.object(r, "register_route"),
            patch("live.paired_pose", return_value=Pose(0, 0, -0.21)),
            patch.object(r.c.feedback.track, "view", return_value={"still": True}),
            patch.object(r, "ask", side_effect=InterruptedError("semantic")) as ask,
            patch("live.vocabulary.observe", return_value={}),
        ):
            with self.assertRaises(InterruptedError):
                r.observe(None)
        self.assertEqual(ask.call_args.args[0], "observe")
        self.assertEqual(ask.call_args.args[1]["locked_identity"], lock.identity)
        self.assertFalse(r.j.confirmed)
