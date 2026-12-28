"""32e33f43: a missing second goal must generate a plan, never a cloud veto."""

import json
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey, decide
from trail import Mark, Pose


class LocalDispatch(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = c.worker = Run(c)
        r.j = Journey(
            [dict(kind="go", goal=name) for name in ["前台", "蓝色指示牌"]], 1
        )
        r.j.index = 1
        r.executive.enter(1, r.j.current)
        self.pic = adapters.sample()
        r.trail.bind(0)
        r.trail.points = [Mark(1, Pose(0, 0, 0), 1), Mark(2, Pose(1, 0, 0), 2)]
        self.t = 0
        self.frame()

    def frame(self):
        self.t += 0.05
        self.c.feedback.track.rows.append(dict(t=self.t, x=1, y=0, yaw=0))
        return self.t, self.pic

    def test_f1f86c72_hidden_target_centroid_is_not_a_departure_direction(self):
        from navigation import Landmark
        from planner import local_goal

        r = self.r
        pose = Pose(1, 0, 0)
        r.j.previous_place = r.here = 1
        old = Landmark()
        old.accept(
            dict(
                action="arrived",
                base_y=840,
                target_visible=True,
                target_x=580,
                target_identity="A",
            ),
            pose,
            0,
            self.pic,
        )
        r.executive.exit_landmark = old
        r.executive.note(1, 738, pose, self.pic, 0)
        r.hint_pose = pose
        obs = local_goal(
            dict(
                proximity="absent",
                target_consistent=False,
                target_x=500,
                match=1,
                goal_en="blue sign",
                evidence="未见",
            ),
            {},
        )
        with (
            patch.object(r, "observe", return_value=(obs, self.t, self.pic)),
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "execute_turn", side_effect=InterruptedError) as turn,
            patch.object(
                r, "recover_plan", side_effect=AssertionError("unnecessary retreat")
            ),
            patch.object(r, "segment", side_effect=AssertionError("unexpected motion")),
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        turn.assert_called_once_with(-24)
        self.assertEqual(r.j.index, 1)
        self.assertIsNone(
            r.executive.exit_issue(
                dict(obs, target_visible=True, target_consistent=True), pose, 0
            )
        )

    def test_f1f86c72_distance_disagreement_tracks_current_object_without_backtracking(
        self,
    ):
        from planner import local_goal

        r = self.r
        r.sent = r.rotated = True
        ex = r.executive
        r.j.previous_place = r.here = self.c.db.save(self.c.site, "前台", self.pic)
        ex.translation_requested = True
        ex.departure = (Pose(0, 0, 0), 0)
        ex.landmark.accept(
            dict(
                target_visible=True,
                target_identity="蓝色指示牌",
                target_x=510,
                base_y=410,
                goal_en="blue sign",
            ),
            Pose(0, 0, 0),
            0,
            self.pic,
        )
        turns = []
        queries = []

        def ask(tool, ctx, images):
            queries.append(tool)
            if tool == "inspect_arrival":
                return dict(proximity="distant", evidence="同一目标，中间仍有地面")
            self.assertEqual(tool, "observe")
            self.assertLessEqual(len(queries), 4)
            return local_goal(
                dict(
                    scene="大厅",
                    match=0,
                    proximity="near",
                    goal_en="blue sign near door, front-right",
                    target_x=508 if turns else 740,
                    base_y=610,
                    target_identity="蓝色指示牌",
                    target_consistent=True,
                    target_box=[491, 458, 528, 607] if turns else [],
                    evidence="目标清晰",
                ),
                ctx,
            )

        def turn(angle):
            turns.append(angle)
            r.sent = False
            return True

        with (
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "execute_turn", side_effect=turn),
            patch.object(r, "recover_plan", side_effect=AssertionError("blind scan")),
            patch.object(r, "segment", side_effect=InterruptedError) as segment,
            patch.object(self.c.feedback.track, "view", return_value={"still": True}),
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        self.assertEqual(turns, [-24])
        self.assertEqual(queries, ["observe", "inspect_arrival"] * 2)
        self.assertIsNone(r.j.confirmed)
        self.assertEqual(r.j.index, 1)
        self.assertIn("blue sign", segment.call_args.args[1])
        self.assertNotIn("right", segment.call_args.args[1])

    def test_local_goal_uses_current_image_not_original_egocentric_direction(self):
        from planner import local_goal

        def prompt(phrase):
            return local_goal(
                dict(
                    proximity="distant",
                    target_consistent=True,
                    target_x=102,
                    match=0,
                    goal_en=phrase,
                ),
                {},
            )["instruction"]

        for phrase in (
            "blue sign ahead-right near door",
            "blue sign, front-right",
            "blue sign at right front",
            "blue sign on the left of the gate, front-right",
        ):
            self.assertNotIn("right", prompt(phrase))
        self.assertIn(
            "left of the gate", prompt("blue sign on the left of the gate, front-right")
        )
        self.assertIn("right side of door", prompt("blue sign on right side of door"))

    def test_distance_review_never_releases_unconfirmed_or_close_goal(self):
        from planner import distance_review

        obs = dict(
            semantic=True,
            action="arrived",
            proximity="near",
            target_visible=True,
            target_consistent=True,
            base_y=606,
            target_x=510,
            target_box=[492, 462, 528, 605],
        )
        proof = dict(proximity="distant")
        for change in (
            dict(target_box=[]),
            dict(target_consistent=False),
            dict(endpoint=True),
            dict(base_y=920),
            dict(base_y=0),
            dict(target_visible=False),
        ):
            self.assertIsNone(distance_review(dict(obs, **change), proof))
        for state in ("near", "uncertain", "absent"):
            self.assertIsNone(distance_review(obs, dict(proximity=state)))

    def test_repeat_distance_conflict_keeps_visible_target_after_policy_stop(self):
        from planner import local_goal

        r = self.r
        r.sent = True
        r.stops = 1
        ex = r.executive
        ex.translation_requested = True
        ex.retries["近景接近"] = 1
        ex.landmark.accept(
            dict(
                target_visible=True,
                target_identity="蓝色指示牌",
                target_x=510,
                base_y=410,
                goal_en="blue sign",
            ),
            Pose(0, 0, 0),
            0,
            self.pic,
        )

        def ask(tool, ctx, images):
            if tool == "inspect_arrival":
                return dict(proximity="distant", evidence="仍有间隔")
            return local_goal(
                dict(
                    scene="大厅",
                    match=0,
                    proximity="near",
                    goal_en="blue sign",
                    target_x=508,
                    base_y=610,
                    target_identity="蓝色指示牌",
                    target_consistent=True,
                    target_box=[491, 458, 528, 607],
                    evidence="目标清晰",
                ),
                ctx,
            )

        with (
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "ask", side_effect=ask) as api,
            patch.object(r, "recover_plan", side_effect=AssertionError("blind scan")),
            patch.object(
                r, "segment", side_effect=AssertionError("policy already stopped")
            ),
            patch.object(r, "wait_for_scene", side_effect=InterruptedError),
            patch.object(self.c.feedback.track, "view", return_value={"still": True}),
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        self.assertLessEqual(api.call_count, 4)
        self.assertIsNone(r.j.confirmed)
        self.assertEqual(r.j.index, 1)

    def test_second_step_hidden_exit_does_not_freeze(self):
        r = self.r
        obs = dict(
            action="help",
            match=2,
            instruction="Stop.",
            evidence="无可靠通路证据",
            target_visible=False,
            clear_leg=False,
            exit_path="blocked",
            ramp_path="unknown",
        )
        with (
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "observe", return_value=(obs, self.t, self.pic)) as observe,
            patch.object(
                r, "map_hint", return_value={"bearing_deg": -14, "observations": 2}
            ),
            patch.object(r, "ask", side_effect=AssertionError("cloud veto")),
            patch.object(r, "segment", side_effect=AssertionError("no blind motion")),
            patch.object(r, "execute_turn", side_effect=InterruptedError) as turn,
            patch.object(
                r, "wait_for_scene", side_effect=AssertionError("passive wait")
            ),
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        turn.assert_called_once_with(-14)
        self.assertEqual(observe.call_count, 1)
        self.assertEqual(r.j.index, 1)

    def test_observer_cannot_command_stop_even_when_evidence_says_blocked(self):
        raw = dict(
            scene="大厅",
            match=0,
            proximity="absent",
            evidence="无可靠通路证据",
            goal_en="blue sign",
            target_x=500,
            base_y=0,
            target_identity="未见",
            target_consistent=False,
        )
        reply = dict(
            output=[
                dict(type="function_call", name="observe", arguments=json.dumps(raw))
            ]
        )
        ctx = dict(
            current=self.r.j.current,
            execution={"mode": "Navigate"},
            visual_leg=True,
            lock_landmark=True,
            goal_observation=True,
            exit_landmark={"identity": "前台", "bearing_deg": 0},
        )
        with patch("adapters.request_model", return_value=reply) as api:
            obs = decide("observe", ctx, [self.pic])
        schema = api.call_args.args[0]["tools"][0]["parameters"]
        self.assertFalse(
            set(schema["properties"])
            & {"clear_leg", "ramp_path", "exit_path", "action", "instruction"}
        )
        self.assertFalse(obs["target_visible"])
        self.assertEqual(obs["action"], "navigate")
        self.assertIn("blue sign", obs["instruction"])
        self.assertNotIn("Stop.", obs["instruction"])

    def test_fresh_goal_reacquired_after_turn_and_handed_off_to_lightnav(self):
        r = self.r
        r.j.previous_place = r.here = self.c.db.save(self.c.site, "前台", self.pic)
        r.executive.note(1, 640, Pose(1, 0, 0), self.pic, 0)
        turn_log = []
        yaw = 0

        def frame():
            t, pic = self.frame()
            self.c.feedback.track.rows[-1]["yaw"] = yaw
            return t, pic

        def turn(angle):
            nonlocal yaw
            import math

            turn_log.append(angle)
            yaw += math.radians(angle)
            frame()
            return True

        def reply(body):
            self.assertEqual(body["tools"][0]["name"], "observe")
            present = bool(turn_log)
            raw = dict(
                scene="大厅",
                match=r.here,
                proximity="distant" if present else "absent",
                evidence="可见" if present else "近景有遮挡",
                goal_en="blue sign",
                target_x=500,
                base_y=420,
                target_identity="蓝色指示牌" if present else "未见",
                target_consistent=present,
            )
            return dict(
                output=[
                    dict(
                        type="function_call", name="observe", arguments=json.dumps(raw)
                    )
                ]
            )

        with (
            patch.object(r, "frame", side_effect=frame),
            patch("adapters.request_model", side_effect=reply) as api,
            patch.object(r, "execute_turn", side_effect=turn),
            patch.object(
                r, "wait_for_scene", side_effect=AssertionError("passive wait")
            ),
            patch.object(r, "segment", side_effect=InterruptedError) as segment,
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        self.assertEqual(api.call_count, 2)
        self.assertEqual(turn_log, [-14])
        self.assertIn("blue sign", segment.call_args.args[1])
        self.assertEqual(r.j.index, 1)

    def test_return_to_leg_start_uses_measured_steps_once(self):
        r = self.r
        r.j.previous_place = 1
        r.trail.points = [
            Mark(1, Pose(-1, 0, 0), 1),
            Mark(2, Pose(0, 0, 0), None),
            Mark(3, Pose(1, 0, 0), None),
        ]
        r.replans = [
            (1, Pose(1, 0, 0), n) for n in ["scan_left", "scan_right", "retreat"]
        ]
        with (
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "ask", side_effect=AssertionError("cloud vote")),
            patch("recovery_plan.Recovery.perform", return_value=True) as skill,
        ):
            self.assertTrue(r.replan({}, self.t, self.pic, "连续 STOP"))
            name, guide = skill.call_args.args
            self.assertEqual(name, "restart_leg")
            self.assertEqual([m.id for m in guide.path], [3, 2, 1])
            self.assertEqual(r.j.index, 1)
            self.assertFalse(r.replan({}, self.t, self.pic, "连续 STOP"))

    def test_translation_cannot_inject_move_or_stop(self):
        from planner import InvalidDecision, local_goal

        for text in ("Stop.", "turn left", "walk backward", "red box then go forward"):
            with self.subTest(text=text), self.assertRaises(InvalidDecision):
                local_goal(
                    dict(
                        proximity="absent",
                        target_consistent=False,
                        goal_en=text,
                        match=0,
                    ),
                    {},
                )

    def test_restart_executes_ordered_edges_and_preserves_goal(self):
        from recovery_plan import Recovery
        from trail import Guide

        r = self.r
        sequence = []
        targets = []
        guide = Guide(
            [
                Mark(3, Pose(1, 0, 0), None),
                Mark(2, Pose(0, 0, 0), None),
                Mark(1, Pose(-1, 0, 0), 1),
            ]
        )

        def move(edge, pose, gen, stamp, pic):
            self.assertEqual(gen, 0)
            self.assertEqual(len(edge.path), 2)
            end = edge.path[1]
            targets.append(end.id)
            self.c.feedback.track.rows[-1]["x"] = end.pose.x
            return True

        rec = Recovery(r, 0, Pose(1, 0, 0), "test")
        with (
            patch.object(
                rec, "face", side_effect=lambda theta: sequence.append(theta) or True
            ),
            patch.object(r, "move_to_view", side_effect=move),
            patch.object(r, "frame", return_value=(1, self.pic)),
        ):
            self.assertTrue(rec.perform("restart_leg", guide))
        self.assertEqual(targets, [2, 1])
        self.assertEqual(sequence[-1], 0)
        self.assertEqual(r.j.index, 1)

    def test_restart_aborts_on_odometry_reset_and_never_skips(self):
        from recovery_plan import Recovery
        from trail import Guide

        rec = Recovery(self.r, 0, Pose(1, 0, 0), "test")
        guide = Guide(list(reversed(self.r.trail.points)))

        def reset(*args):
            self.c.feedback.track.generation += 1
            return True

        with (
            patch.object(rec, "face", side_effect=reset),
            patch.object(self.r, "move_to_view") as move,
        ):
            self.assertFalse(rec.perform("restart_leg", guide))
            move.assert_not_called()
        self.assertEqual(self.r.j.index, 1)
