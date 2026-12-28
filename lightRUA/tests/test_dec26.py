"""Closed-loop regressions with offline sensor fixtures."""

import math
import unittest

import harness
import intent
from navigation import Executive, Landmark
import planner
from trail import Pose

DOOR = "自主探索寻找一间会议室，走到该会议室门口停下"


class Contract(unittest.TestCase):
    def test_threshold_intent_survives_target_loss(self):
        obs = planner.local_goal(
            dict(
                match=0,
                goal_en="a meeting room doorway",
                target_consistent=False,
                proximity="absent",
                target_x=500,
            ),
            dict(current=dict(goal=DOOR)),
        )
        lock = Landmark()
        lock.goal_en = "a room with chairs"
        self.assertIn("outside", lock.search(obs)["instruction"])

    def test_transition_is_scoped_and_not_an_arrival_by_itself(self):
        a = dict(
            scene="会议桌椅",
            entry_side="inside",
            room_evidence="compatible",
            target_visible=True,
            target_consistent=True,
            target_x=500,
            base_y=550,
            entry_transition="at_threshold",
        )
        self.assertEqual(intent.entry_decision(DOOR, a, True), "inspect")
        self.assertEqual(
            intent.entry_decision(DOOR, a, True, history=True), "threshold"
        )
        for changes in [
            dict(room_evidence="contradicted"),
            dict(entry_transition="passed"),
            dict(target_consistent=False),
        ]:
            self.assertNotEqual(
                intent.entry_decision(DOOR, dict(a, **changes), True, history=True),
                "threshold",
            )
        self.assertIsNone(intent.entry_decision("进入会议室", a, True, history=True))
        self.assertIsNone(intent.entry_decision(DOOR, a, False, history=True))
        self.assertIn(
            "entry_transition",
            planner.goal_observation(
                dict(current=dict(goal=DOOR), entry_history=[1, 2])
            )[1]["properties"],
        )

    def test_no_cross_epoch_or_stale_frames(self):
        origin = Pose(0, 0, 0)
        frames = [
            (0, 2, 1, Pose(-0.9, 0, 0), b"a"),
            (0, 2, 1.5, Pose(-0.45, 0, 0), b"b"),
            (0, 2, 2, origin, b"c"),
        ]
        self.assertEqual(len(intent.entry_history(frames, 0, 2, 2.5, origin)), 2)
        for step, gen, ts in [(0, 3, 2.5), (1, 2, 2.5), (0, 2, 10)]:
            self.assertFalse(intent.entry_history(frames, step, gen, ts, origin))

    def test_search_does_not_interrupt_straight_progress_or_tracking(self):
        for seen in (False, True):
            watch = harness.SearchProgress()
            for i in range(40):
                self.assertFalse(
                    watch.update(
                        i * 0.4, Pose(i * 0.21, 0, 0 if not seen else i * 0.25), seen
                    )
                )
        watch = harness.SearchProgress()
        self.assertTrue(
            any(
                watch.update(
                    i * 0.4,
                    Pose(math.cos(i * 0.32), math.sin(i * 0.32), i * 0.32),
                    False,
                )
                for i in range(26)
            )
        )

    def test_later_goal_must_not_use_wrong_hypothesis(self):
        ex = Executive()
        ex.enter(0, dict(kind="go", goal="前往展柜"))
        ex.note(1, 545, Pose(0.25, 3.43, -0.028), b"first", 1)
        stop = Pose(2.67, 3.26, 2.156)
        ex.note(1, 580, stop, b"late", 1)
        ex.enter(1, dict(kind="go", goal="前往白门旁的灭火器"))
        self.assertIsNone(ex.alternate_view(stop, 2))
        angle, why = ex.alternate_view(stop, 1)
        self.assertLess(angle, -45)
        self.assertIsNone(ex.alternate_view(Pose(2.67, 3.26, -0.1), 1))
        ex.restore_sighting(stop, 1)
        self.assertEqual(ex.recall(stop, 1), ({"step": 1, "image_x": 545}, b"first"))
        ex.translation_requested = True
        self.assertIsNone(ex.alternate_view(stop, 1))


class Integration(unittest.TestCase):
    def setUp(self):
        import test_goal_grounding

        test_goal_grounding.Execution.setUp(self)
        self.f.r.j.current["goal"] = DOOR
        self.f.r.j.previous_place = None
        self.f.r.executive.landmark.last_ray = None

    def test_rejected_local_direction_cannot_override_earlier_photo(self):
        from unittest.mock import patch

        r = self.f.r
        ex = r.executive
        epoch = self.f.track.generation
        ex.translation_requested = False
        station = Pose(4, 0, 2.15)
        ex.note(0, 545, Pose(1, 0, 0), b"first", epoch)
        ex.note(0, 580, station, b"late", epoch)
        hint = dict(source="local", observer=[4, 0], bearing_deg=-8, observations=2)
        with patch("live.harness.lookup", return_value=hint):
            self.assertEqual(r.map_hint(station, epoch), hint)
            ex.look_attempts = 1
            ex.restore_sighting(station, epoch)
            self.assertIsNone(r.map_hint(Pose(4, 0, 0.67), epoch))
        self.assertIsNone(ex.look_direction(Pose(4, 0, 0.67), epoch))

    def test_threshold_transition_keeps_history_separate_from_furniture(self):
        import time
        from unittest.mock import patch
        from test_goal_grounding import candidate

        f = self.f
        r = f.r
        now = time.monotonic()
        early, late = f.pic + b"a", f.pic + b"b"
        for t, x, pic in [
            (now - 3.1, 3.2, early),
            (now - 2.7, 3.64, late),
            (now - 2.3, 3.92, f.pic),
        ]:
            r.approach_frames.append((0, f.track.generation, t, Pose(x, 0, 0), pic))

        def answer(tool, ctx, images):
            self.assertEqual(tool, "observe")
            self.assertEqual(ctx["entry_history"], ctx["references"][-2:])
            self.assertEqual(images[-2:], [early, late])
            return candidate(
                action="arrived",
                entry_side="inside",
                room_evidence="compatible",
                entry_transition="at_threshold",
                scene="室内成排桌椅",
                goal_en="a meeting room doorway",
                target_identity="有成排会议桌的会议室",
                target_x=575,
                base_y=545,
                proximity="near",
                target_box=[438, 375, 716, 548],
            )

        with (
            patch.object(r, "ask", side_effect=answer) as ask,
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("crossing")),
            patch.object(r, "execute_turn", side_effect=AssertionError("turn")),
            patch.object(f.c.db.spatial, "note") as note,
        ):
            result = r.execute()
        self.assertTrue(r.j.done, result)
        ask.assert_called_once()
        note.assert_not_called()

    def test_stop_without_a_visible_entry_replans_before_new_motion(self):
        import time
        from unittest.mock import patch
        from test_goal_grounding import candidate

        f = self.f
        r = f.r
        absent = candidate(
            target_visible=False,
            target_consistent=False,
            proximity="absent",
            base_y=0,
            target_box=[],
            target_identity="",
            goal_en="a meeting room doorway",
            scene="灰色表面，无法辨认固定地标或门洞",
            entry_side="unknown",
            room_evidence="unknown",
        )
        with (
            patch.object(r, "ask", return_value=absent),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("same direction")),
            patch.object(
                r, "execute_turn", side_effect=AssertionError("phantom doorway")
            ),
            patch.object(r, "recover_view", return_value=False),
            patch.object(r, "recover_plan", side_effect=InterruptedError("replan")),
            self.assertRaisesRegex(InterruptedError, "replan"),
        ):
            r.execute()
        self.assertFalse(r.j.done)

    def test_search_detour_observes_before_recovery(self):
        import time
        from unittest.mock import patch
        from test_goal_grounding import candidate

        f = self.f
        r = f.r
        r.stops = 0
        steps = []

        def observe(*args, **kwargs):
            steps.append("observe")
            return (
                candidate(
                    target_visible=False,
                    target_consistent=False,
                    proximity="absent",
                    base_y=0,
                    target_box=[],
                    target_identity="",
                    instruction="Find a meeting room doorway.",
                ),
                time.monotonic(),
                f.pic,
            )

        def segment(*args, **kwargs):
            steps.append("run")
            if steps.count("run") > 1:
                self.fail("unobserved restart")
            r.sent = True
            r.monitor.state = "search_detour"
            return "recheck_course"

        with (
            patch.object(r, "observe", side_effect=observe),
            patch.object(r, "segment", side_effect=segment),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch.object(r, "recover_view", return_value=False),
            patch.object(r, "await_stop", side_effect=lambda: steps.append("still")),
            patch.object(r, "recover_plan", side_effect=InterruptedError("replan")),
            self.assertRaisesRegex(InterruptedError, "replan"),
        ):
            r.execute()
        self.assertEqual(steps.count("run"), 1)
        after = steps[steps.index("run") + 1 :]
        self.assertEqual(after[-1], "observe")
        self.assertTrue(after[:-1] and set(after[:-1]) == {"still"})
        self.assertFalse(r.j.done)
