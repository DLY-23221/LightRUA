"""The tracked object reached the RGB mask before it reached the robot."""

import time
import unittest
from unittest.mock import patch

import adapters
import harness
import instance
from trail import Pose
from test_approach36 import frame
import test_parked_goal


class EdgeReplan(unittest.TestCase):
    def setUp(self):
        f = self.f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = self.r = f.r
        r.watch_visual = r.visual_leg = True
        r.j.current["goal"] = "去白门旁的红色灭火器跟前"
        r.j.previous_place = r.j.start
        r.executive.landmark.identity = "白门旁红色灭火器"
        r.executive.landmark.goal_en = "red fire extinguisher"
        r.hint_pose = Pose(0, 0, 0)
        r.bind_step()

    def expansion(self):
        r = self.r
        r.growth = instance.Growth.start(frame(230, 9), 599, 505)
        r.growth_origin = r.hint_pose
        with patch("live.paired_pose", return_value=self.f.pose):
            for i, (x, h) in enumerate(
                [
                    (230, 9),
                    (234, 11),
                    (239, 14),
                    (244, 17),
                    (250, 20),
                    (257, 24),
                    (264, 27),
                ]
            ):
                if r.check_growth(i * 0.4, frame(x, h)):
                    break
        self.assertTrue(r.growth.edge)
        self.assertTrue(r.route_hit)

    def test_edge_reframes_before_fresh_navigation(self):
        self.expansion()
        f = self.f
        r = self.r
        self.assertFalse(r.parked_goal())
        self.assertFalse(r.j.done)
        r.handoff.end(
            r.handoff.active,
            False,
            True,
            {"best": None, "rejected": []},
            "edge_lost",
            3.23,
            [],
        )
        turns = []
        pose = f.pose

        def turn(angle):
            turns.append(angle)
            return True

        def ask(name, context, images):
            self.assertEqual(name, "observe")
            self.assertIn("locked_identity", context)
            self.assertEqual(context["recovery_context"]["state"], "edge_lost")
            self.assertEqual(adapters.effort(name, context), "high")
            return dict(
                semantic=True,
                action="navigate",
                proximity="distant",
                target_visible=True,
                target_consistent=True,
                target_identity="红色灭火器",
                target_x=510,
                aim_x=510,
                base_y=564,
                scene="门口",
                evidence="仍远",
                goal_en="red fire extinguisher",
                match=0,
                instruction="Walk to the red fire extinguisher and stop.",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch.object(r, "await_stop"),
            patch("live.paired_pose", return_value=pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "execute_turn", side_effect=turn),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment", side_effect=InterruptedError) as move,
        ):
            r.approach_due = False
            r.observe_approach()
            self.assertEqual(len(turns), 1)
            self.assertLess(turns[0], 0)
            with self.assertRaises(InterruptedError):
                r.execute()
            move.assert_called_once()
            self.assertFalse(r.j.done)

    def test_near_or_lost_not_allowed_to_clear_endpoint(self):
        r = self.r
        r.park_goal("observation_position")
        self.assertFalse(r.request_target_view(2, 0, self.f.pose, -0.3, "edge"))
        self.assertTrue(r.parked_goal())

    def test_unresolved_semantics_retains_current_step(self):
        r = self.r
        r.telemetry.steps = []
        with patch.object(
            r, "execute", return_value="近处仍无法确认原目标，已停车，任务未完成"
        ):
            r.run_mission()
        self.assertTrue(self.f.c.paused)
        saved = self.f.c.paused_run.mission
        self.assertIsNot(saved.j, r.j)
        self.assertEqual(saved.trail.id, r.trail.id)
        self.assertEqual(saved.j.current, r.j.current)
        self.assertEqual(saved.j.index, r.j.index)
        self.assertFalse(r.j.done)

    def test_report_scopes_high_effort_to_unresolved_episode(self):
        r = self.r
        token = r.handoff.active
        r.handoff.end(
            token,
            False,
            False,
            {"best": None},
            "deviating",
            0.3,
            ["scan_left", "scan_right"],
        )
        advice = r.handoff.recovery_context(token)
        self.assertTrue(advice)
        self.assertEqual(
            adapters.effort("observe", dict(recovery_context=advice)), "high"
        )
        self.assertEqual(adapters.effort("observe", {}), "none")
        self.assertIsNone(r.handoff.recovery_context(token._replace(step=123)))

    def test_actual_pivot_outcomes_supersede_stale_skill_history(self):
        h = self.r.handoff
        t = h.active
        h.end(t, False, False, {"best": None}, "uncertain", 0, [])
        actions = [
            dict(strategy="scan_left", turn_deg=20, success=True),
            dict(strategy="scan_right", turn_deg=-55, success=False),
        ]
        self.assertIsNone(h.recovery_context(t, [(t, actions[0])]))
        result = h.recovery_context(t, [(t, a) for a in actions])
        self.assertEqual(result["attempts"], ["scan_left", "scan_right"])
        self.assertEqual(result["outcomes"][1]["turn_deg"], -55)
        self.assertFalse(result["outcomes"][1]["success"])
        self.assertFalse(h.report["attempts"])
        self.assertIsNone(
            h.recovery_context(
                t, [(t._replace(epoch=t.epoch - 1), row) for row in actions]
            )
        )

    def test_rank_only_executable_alternatives(self):
        order = ["scan_left", "scan_right", "retreat"]
        self.assertEqual(
            harness.prefer(order, ["scan_left", "scan_right"], "scan_right")[0],
            "scan_right",
        )
        for invalid in ("retreat", "finish", "advance", "other", None):
            self.assertEqual(
                harness.prefer(order, ["scan_left", "scan_right"], invalid), order
            )

    def test_actual_request_budget_and_evidence(self):
        import json
        import os
        from test_goal_grounding import candidate

        r = self.r
        context = dict(
            goal_observation=True,
            current=r.j.current,
            recovery_context=dict(
                state="edge_lost", attempts=["scan_left", "scan_right"]
            ),
        )
        base = {
            k: v
            for k, v in candidate(proximity="absent", target_consistent=False).items()
            if k
            not in (
                "aim_x",
                "target_visible",
                "semantic",
                "action",
                "instruction",
                "target_box",
            )
        }
        with (
            patch.dict(os.environ, LIGHTRUA_QWEN_REASONING="adaptive"),
            patch("adapters.provider._host", return_value="test.example"),
            patch("adapters.provider._key", return_value="fake"),
            patch("adapters.model_addresses", return_value=["192.0.2.1"]),
            patch("adapters.pooled_client") as client,
        ):
            post = client.return_value.post
            for i in range(2):
                result = dict(base, view_preference="scan_right") if not i else base
                post.return_value.json.return_value = dict(
                    output=[
                        dict(type="reasoning", text="private"),
                        dict(
                            type="function_call",
                            name="observe",
                            arguments=json.dumps(result),
                        ),
                    ]
                )
                answer = r.ask_once("observe", context, [self.f.pic])
                self.assertEqual(
                    answer.get("view_preference"), "scan_right" if not i else None
                )
                self.assertNotEqual(answer["action"], "arrived")
                body = post.call_args.kwargs["json"]
                self.assertEqual(body["reasoning"]["effort"], "none" if i else "high")
                if not i:
                    self.assertEqual(body["max_output_tokens"], 8192)
                    self.assertEqual(post.call_args.kwargs["timeout"].read, 55)
            self.assertEqual(post.call_count, 2)

    def test_complex_review_counted_separately(self):
        d = harness.summary(
            [
                dict(
                    kind="cloud",
                    effort="high",
                    ms=1200,
                    usage=dict(reasoning_tokens=26),
                )
            ]
        )
        self.assertEqual(
            (d["high_calls"], d["high_ms"], d["high_tokens"], d["low_calls"]),
            (1, 1200, 26, 0),
        )

    def test_endpoint_conflict_deliberates_without_overriding_identity(self):
        ctx = {"endpoint_dispute": True}
        self.assertEqual(adapters.effort("inspect_endpoint", ctx), "high")
        self.assertEqual(
            adapters.effort("inspect_endpoint", dict(ctx, identity_only=True)), "none"
        )

    def test_unavailable_cloud_preserves_goal_not_success(self):
        import httpx

        r = self.r
        r.telemetry.steps = [dict(s) for s in r.j.steps]
        with (
            patch.object(
                r, "execute", side_effect=lambda: r.ask("observe", {}, [self.f.pic])
            ),
            patch.object(
                r, "ask_once", side_effect=httpx.ReadTimeout("offline")
            ) as query,
            patch("live.time.sleep"),
        ):
            r.run_mission()
        self.assertEqual(query.call_count, 3)
        saved = self.f.c.paused_run.mission
        self.assertIsNot(saved.j, r.j)
        self.assertEqual(saved.trail.id, r.trail.id)
        self.assertEqual(saved.j.current, r.j.current)
        self.assertEqual(saved.j.index, r.j.index)
        self.assertTrue(self.f.c.paused)
        self.assertFalse(r.j.done)


class RecoverySelection(unittest.TestCase):
    def setUp(self):
        from test_recovery_plan import Recovery

        f = self.f = Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)

    def test_axis_uncertainty_uses_current_target_for_stationary_view(self):
        import math

        f = self.f
        r = f.r
        r.exit_conflict = True
        r.executive.landmark.last_ray = (Pose(f.x, 0, 0), math.radians(-11.6), 0)
        with (
            patch.object(r.executive, "exit_bearing", return_value=math.radians(-0.1)),
            patch.object(r, "map_hint", return_value=None),
        ):
            self.assertTrue(f.run_recovery())
        self.assertEqual(f.actions, ["turn"])
        self.assertAlmostEqual(math.degrees(f.yaw), -12, delta=0.5)

    def test_advice_reaches_real_recovery_skill(self):
        f = self.f
        r = f.r
        r.trail.points = r.trail.points[-1:]
        with (
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(r, "map_hint", return_value=None),
            patch.object(r, "execute_turn", side_effect=f.turn),
        ):
            self.assertTrue(
                r.replan(
                    dict(
                        view_preference="scan_right",
                        action="ambiguous",
                        target_visible=False,
                    ),
                    f.t,
                    f.pic,
                    "视野丢失",
                )
            )
        self.assertEqual(f.actions, ["turn"])
        self.assertLess(f.yaw, 0)
        self.assertEqual(r.j.index, 1)
