"""2da081e5 passed the tall plant, then began walking to short plants by the wall."""

import time
import unittest
from unittest.mock import patch

import httpx

import adapters
from live import Live, Run
from navigation import Executive
from planner import Journey, model_for
from trail import Pose

goal = dict(kind="go", goal="走到前方有绿色植物的立柱附近")
second = dict(kind="go", goal="前往远处白色大门左侧的红色灭火器附近")
identity = "木色立柱旁的白盆高绿植"


def view(**changes):
    return dict(
        dict(
            scene="大厅",
            evidence="绿植",
            instruction="Walk straight ahead and stop.",
            action="navigate",
            target_visible=True,
            match=0,
            clear_leg=True,
            aim_x=500,
            near_ramp=False,
            target_x=518,
            base_y=600,
            target_identity=identity,
            target_consistent=True,
        ),
        **changes,
    )


class Lock(unittest.TestCase):
    def test_near_approach_stops_before_passing_frame_168(self):
        ex = Executive()
        ex.enter(0, goal)
        p = Pose(2.18, 2.92, 0.84)
        ex.visit(p)
        ex.landmark.accept(view(base_y=760), p, 7, b"plant")
        self.assertFalse(ex.leg_done(Pose(2.45, 3.12, 0.7)))
        self.assertTrue(ex.leg_done(Pose(2.91, 3.53, 0.6)))
        ex.enter(1, second)
        self.assertIsNone(ex.landmark.photo)
        self.assertFalse(ex.leg_done(p))

    def test_impossible_direction_blocks_another_plant_even_if_claimed_same(self):
        ex = Executive()
        ex.enter(0, goal)
        lock = ex.landmark
        lock.accept(view(), Pose(2.18, 2.92, 0.84), 7, b"plant")
        self.assertTrue(lock.conflict(view(target_x=735), Pose(3.86, 4, 0.38), 7))
        self.assertFalse(lock.conflict(view(target_x=304), Pose(2.91, 3.53, 0.6), 7))
        self.assertFalse(lock.conflict(view(target_x=735), Pose(3.86, 4, 0.38), 8))

    def test_rechecks_keep_first_reference_and_do_not_execute_substitute(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        r.j = Journey([goal, second], None)
        contexts = []
        moves = []
        jpeg = adapters.sample()

        def ask(name, ctx, images):
            self.assertEqual(name, "observe")
            contexts.append(ctx)
            if len(contexts) == 1:
                return view()
            self.assertEqual(ctx["locked_identity"], identity)
            self.assertEqual(ctx["references"][-1], {"locked_step": 0})
            self.assertEqual(len(images), 1 + len(ctx["references"]))
            return view(
                target_consistent=False,
                target_identity="白墙边低矮绿植",
                sightings=[dict(step=1, image_x=100)],
            )

        def move(*args):
            moves.append(args)
            r.sent = True
            if len(moves) > 1:
                self.fail("substituted landmark")

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), jpeg)),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment", side_effect=move),
            patch("live.paired_pose", return_value=Pose(0, 0, 0)),
        ):
            self.assertIn("未完成", r.execute())
        self.assertEqual(len(moves), 1)
        self.assertEqual(r.j.index, 0)
        self.assertFalse(r.executive.sightings)
        self.assertTrue(any(e["kind"] == "landmark_conflict" for e in r.pending))

    def test_recovery_timeout_keeps_flash_for_same_stopped_visual_check(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = True
        r = Run(c)
        ctx = dict(
            current=goal,
            visual_leg=True,
            relocalize="轨迹冲突",
            locked_identity=identity,
        )
        self.assertEqual(model_for("observe", ctx), adapters.MODEL)
        with (
            patch(
                "live.decide", side_effect=[httpx.ReadTimeout("late"), view()]
            ) as model,
            patch("live.time.sleep"),
        ):
            r.ask("observe", ctx, [adapters.sample()])
        retry = model.call_args_list[-1].args[1]
        self.assertEqual(model_for("observe", retry), "qwen3.8-flash")
        self.assertEqual(retry["locked_identity"], identity)
        self.assertEqual(model_for("observe", ctx), adapters.MODEL)
        self.assertIsNone(c.motor)

    def test_patch_comparison_is_local_and_preserves_first_photo(self):
        import numpy as np

        from local_vision import patch_support

        a = np.zeros((16, 16, 2))
        a[:, :, 0] = 1
        b = a.copy()
        b[:, 5:12] = [0, 1]
        self.assertEqual(patch_support(a, 520, b, 510), 0.0)
        self.assertEqual(patch_support(a, 520, b, 0), 1.0)
        self.assertEqual(patch_support(a, 1000, b, 1000), 1.0)
        ex = Executive()
        ex.landmark.accept(view(), None, 7, b"first")
        ex.landmark.accept(view(target_identity="靠近柱子"), None, 7, b"second")
        self.assertEqual(ex.landmark.photo, b"first")
        self.assertEqual(ex.landmark.identity, identity)
        self.assertEqual(ex.landmark.last_view, (b"second", 518))

    def test_weak_local_support_vetoes_false_match_and_false_arrival(self):
        for action in ("navigate", "arrived"):
            ex = Executive()
            ex.landmark.accept(view(), None, 7, b"first")
            self.assertTrue(ex.landmark.conflict(view(action=action), None, 7, 0.4))
            self.assertIsNone(ex.landmark.conflict(view(action=action), None, 7, 0.81))

    def test_locked_visual_goal_advances_only_after_proof_and_resets_for_next(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        r.j = Journey([goal, second], None)
        jpeg = adapters.sample()
        position = 0
        asks = []

        def ask(name, ctx, images):
            asks.append(name)
            if name == "inspect_arrival":
                self.assertEqual(ctx["required_appearance"], identity)
                self.assertEqual(len(images), 1)
                return dict(proximity="near", evidence="木色立柱旁白盆高绿植在脚边")
            if r.j.index == 1:
                self.assertNotIn("locked_identity", ctx)
                self.assertFalse(ctx["left_previous"])
                self.assertIn("灭火器", ctx["current"]["goal"])
                return view(action="help", target_visible=False)
            if not position:
                return view(base_y=760)
            self.assertEqual(ctx["locked_identity"], identity)
            return view(action="arrived", target_x=420, base_y=900)

        def simulate(*args):
            nonlocal position
            self.assertEqual(r.executive.landmark.interval, 0.7)
            position = 0.7
            r.sent = r.executive.translation_requested = True

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), jpeg)),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment", side_effect=simulate) as moves,
            patch("live.paired_pose", side_effect=lambda *a: Pose(position, 0, 0)),
            patch.object(c.feedback.track, "view", return_value={"still": True}),
        ):
            r.execute()
        self.assertEqual(r.j.index, 1)
        moves.assert_called_once()
        self.assertEqual(asks[:4], ["observe", "observe", "inspect_arrival", "observe"])
        self.assertEqual(asks.count("inspect_arrival"), 1)

    def test_first_view_at_medium_height_and_later_closeup(self):
        ex = Executive()
        ex.enter(0, goal)
        ex.landmark.accept(view(base_y=620), Pose(0, 0, 0), 1, b"first")
        self.assertEqual(ex.landmark.interval, 1.2)
        ex.landmark.accept(view(base_y=620), Pose(1.2, 0, 0), 1, b"second")
        self.assertEqual(ex.landmark.interval, 0.7)


class TimeoutRetry(unittest.TestCase):
    def test_flash_timeout_retries_flash_on_same_landmark(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = True
        r = Run(c)
        ctx = dict(current=goal, visual_leg=True, locked_identity=identity)
        with (
            patch(
                "live.decide", side_effect=[httpx.ReadTimeout("late"), view()]
            ) as model,
            patch("live.time.sleep"),
        ):
            r.ask("observe", ctx, [adapters.sample()])
        self.assertEqual(
            [model_for("observe", c.args[1]) for c in model.call_args_list],
            ["qwen3.8-flash", adapters.MODEL],
        )
        self.assertEqual(model.call_args_list[-1].args[1]["locked_identity"], identity)
        self.assertEqual(model_for("observe", ctx), "qwen3.8-flash")
