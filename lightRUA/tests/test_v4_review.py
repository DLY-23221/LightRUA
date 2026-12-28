"""End-to-end regressions for the local execution supervisor."""

import unittest
import harness
from trail import Pose


class Episode(unittest.TestCase):
    def test_recovery_cannot_credit_a_different_step_or_generation(self):
        from audit_v4 import metrics

        for step, epoch in [(0, 2), (1, 1)]:
            m = metrics(
                [
                    dict(kind="replan_result", step=0, goal_epoch=1, success=True),
                    dict(kind="verified", step=step, goal_epoch=epoch),
                ]
            )
            self.assertFalse(m.get("verified_after"))
            self.assertEqual(m["unresolved_after"], 1)

    def test_run_links_request_and_verification_to_same_goal(self):
        import live
        import planner

        c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = live.Run(c)
        r.j = planner.Journey([dict(kind="go", goal="到门边")], None)
        token = r.bind_step()
        r.record("request", speed=[0.2, 0, 0])
        r.record("verified", node=4, goal="到门边")
        self.assertEqual(
            [row["goal_epoch"] for row in list(r.pending)[-3:]], [token.epoch] * 3
        )
        self.assertEqual(r.pending[-1]["instance_node"], 4)
        self.assertEqual(r.diagnostics["verdict"], "verified")


class Identity(unittest.TestCase):
    def test_conflict_is_scoped_to_direction_not_entire_category(self):
        c = harness.Candidates()
        p = Pose(0, 0, 0)
        c.note(0, 1, "蓝椅子", 0.5, None, p)
        c.note(0, 2, "蓝椅子", -0.5, None, p)
        self.assertIsNone(c.direction(0, p))
        c.note(0, 3, "蓝椅子", -0.48, "与原参照冲突", p)
        self.assertAlmostEqual(c.direction(0, p), 28.648, places=2)
        s = c.summary(0)
        self.assertNotEqual(s["best"]["candidate_id"], s["rejected"][0]["candidate_id"])
        c.note(0, 4, "蓝椅子", 0.5, "身份冲突", p)
        self.assertIsNone(c.direction(0, p))
        c.note(0, 5, "蓝椅子", 0.5, None, p)
        self.assertIsNone(c.direction(0, p))
        c.note(0, 6, "蓝椅子", 0.5, None, p)
        self.assertIsNotNone(c.direction(0, p))


class Geometry(unittest.TestCase):
    def test_use_command_at_exposure_and_honor_brake_and_expiry(self):
        m = harness.Monitor()
        m.command(1, 0.4, 1.5)
        m.command(1.4, 0, 2)
        self.assertEqual(m.demand(1.3), 0.4)
        self.assertEqual(m.demand(1.4), 0)
        self.assertEqual(m.demand(0.9), 0)
        m.command(2, 0.5, 2.25)
        self.assertEqual(m.demand(2.3), 0)

    def test_stall_needs_sustained_demand_deviation_needs_target_loss(self):
        m = harness.Monitor()
        for i in range(9):
            m.observe(0, i * 0.4, Pose(0, 0, 0), 0.3, None, None)
        self.assertEqual(m.review(False), "stalled")
        for i in range(7):
            m.observe(1, i * 0.35, Pose(i * 0.22, 0, 0), 0.4, (-1.0, 0), None)
        self.assertIsNone(m.review(True))
        self.assertEqual(m.review(False), "deviating")
        m.observe(1, 2.5, Pose(1.4, 0, 0), 0, (-1.0, 0), None)
        self.assertIsNone(m.review(False))

    def test_oscillating_translation_is_not_stationary(self):
        m = harness.Monitor()
        for i in range(9):
            m.observe(0, i * 0.32, Pose(0.2 * (i % 2), 0, 0), 0.3, None, None)
        self.assertNotEqual(m.state, "stalled")


class Planning(unittest.TestCase):
    def test_prepared_plan_consumed_only_under_matching_preconditions(self):
        import tempfile
        from pathlib import Path
        from planner import Places
        from skill_tree import SkillTree

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "places.db"
            store = Places(path)
            store.close()
            key = ("s", "r", "v", 2, 3, "返回起点", 0, (), "return", 7)
            ready = harness.prepare(path, key, Pose(0, 0, 0))
        tree = SkillTree()
        self.addCleanup(tree.close)
        self.assertEqual(
            tree.choose(2, route=True, prepared=ready["plans"]), "route_follow"
        )
        self.assertTrue(tree.used_plan)
        self.assertEqual(
            tree.choose(2, visible=True, prepared=ready["plans"]), "navigate"
        )
        self.assertFalse(tree.used_plan)
        for bad in [
            ["route_follow"],
            ["retreat", "observe_scene", "navigate"],
            ["navigate"],
        ]:
            self.assertEqual(
                tree.choose(2, route=True, prepared={"route_follow": bad}),
                "route_follow",
            )
            self.assertFalse(tree.used_plan)
        self.assertEqual(
            tree.choose(2, visible=False, prepared=ready["plans"]), "explore"
        )
        self.assertFalse(tree.used_plan)

    def test_failed_recovery_does_not_earn_a_positive_vote(self):
        h = harness.RecoveryHistory()
        p = Pose(0, 0, 0)
        h.begin("x", p, "scan_left", 1, False, executed=False)
        result = h.after("x", Pose(0, 0, 0.5), 2, True)
        self.assertEqual(result["effect"], "failed")
        self.assertEqual(
            h.rank("x", p, 0, ["scan_left", "scan_right"])[0], "scan_right"
        )
        self.assertEqual(
            harness.summary([dict(kind="recovery_evidence", **result)])["failed"], 1
        )

    def test_changed_view_without_target_does_not_repeat_same_scan(self):
        h = harness.RecoveryHistory()
        p = Pose(0, 0, 0)
        h.begin("x", p, "scan_left", 1, False)
        self.assertEqual(h.after("x", Pose(0, 0, 1.3), 2, False)["effect"], "new_view")
        self.assertEqual(
            h.rank("x", p, 0, ["scan_left", "scan_right"])[0], "scan_right"
        )


class Cloud(unittest.TestCase):
    def test_adaptive_reasoning_only_for_deliberation_never_store_reasoning(self):
        import os
        import json
        from unittest.mock import patch
        import adapters
        import live

        c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = live.Run(c)
        reply = {
            "output": [
                {"type": "reasoning", "text": "private reasoning"},
                {
                    "type": "function_call",
                    "name": "plan",
                    "arguments": json.dumps(
                        {"steps": [dict(kind="go", goal="去展厅")]}
                    ),
                },
            ],
            "usage": {
                "input_tokens": 60,
                "output_tokens": 90,
                "output_tokens_details": {"reasoning_tokens": 56},
            },
        }
        with (
            patch.dict(os.environ, LIGHTRUA_QWEN_REASONING="adaptive"),
            patch("adapters.provider._host", return_value="test.example"),
            patch("adapters.provider._key", return_value="fake"),
            patch("adapters.model_addresses", return_value=["192.0.2.1"]),
            patch("adapters.pooled_client") as client,
        ):
            post = client.return_value.post
            post.return_value.json.return_value = reply
            r.ask("plan", {}, [adapters.sample()])
            body = post.call_args.kwargs["json"]
            self.assertEqual(body["reasoning"]["effort"], "low")
            self.assertGreater(body["max_output_tokens"], 1600)
            self.assertEqual(body["model"], "qwen4-max")
            self.assertFalse(body["store"])
            events = c.db.events(r.site, r.trail.id)
            self.assertNotIn("private reasoning", str(events))
            self.assertEqual(events[-1]["usage"]["reasoning_tokens"], 56)
            self.assertEqual(adapters.effort("observe", {"候选消歧": "两处"}), "low")
            self.assertEqual(adapters.effort("observe", {}), "none")
            self.assertEqual(adapters.effort("review", {"候选消歧": "两处"}), "none")
            self.assertEqual(adapters.effort("inspect_endpoint", {}), "none")
            self.assertEqual(
                adapters.effort(
                    "observe",
                    {
                        "current": {"kind": "follow"},
                        "relocalize": "x",
                        "候选消歧": "两处",
                    },
                ),
                "none",
            )
            self.assertEqual(
                adapters.effort("observe", {"execution": {"replan": {"attempt": 2}}}),
                "low",
            )


class MapEvidence(unittest.TestCase):
    def setUp(self):
        import planner

        self.store = planner.Places(":memory:")
        self.addCleanup(self.store.close)
        self.db = self.store.db
        self.a, self.b = 1, 2

    def passage(self, run, a=1, b=2, d=1.0):
        from trail import Mark
        from types import SimpleNamespace

        points = []
        for x, node in [(0, a), (d / 2, None), (d, b)]:
            pose = Pose(x, 0, 0)
            points.append(
                Mark(
                    self.store.add_frame(
                        "s", run, pose, "place" if node else "sample", node, None
                    ),
                    pose,
                    node,
                )
            )
        self.store.traversed("s", SimpleNamespace(id=run, points=points))

    def log(self, run, legacy=False, node=2, finish="各段已通过视觉核验"):
        tag = {} if legacy else {"task_kind": "go"}
        self.store.append_events(
            "s",
            run,
            [
                dict(kind="start", step=0),
                dict(kind="request", speed=[0.3, 0, 0], step=0),
                dict(
                    kind="verified", step=0, node=node, goal="展台", completed=1, **tag
                ),
                dict(kind="finish", step=1, message=finish),
            ],
        )

    def label(self, run, **changes):
        self.store.assess(
            "s",
            dict(
                dict(
                    run=run,
                    outcome="success",
                    interventions=0,
                    collision=False,
                    corrections=[],
                ),
                **changes,
            ),
        )

    def test_legacy_needs_named_evidence_measured_edge_and_positive_finish(self):
        from spatial import history_evidence

        for r in ("legacy", "incomplete", "unknown"):
            self.passage(r)
            if r != "unknown":
                self.store.spatial.note("s", r, 0, "展台", 1, Pose(0, 0, 0), 500)
            self.log(
                r,
                legacy=True,
                finish="保留进度" if r == "incomplete" else "各段已通过视觉核验",
            )
        self.assertTrue(history_evidence(self.db, "s", "legacy", 2))
        self.assertFalse(history_evidence(self.db, "s", "legacy", 3))
        for r in ("incomplete", "unknown"):
            self.assertFalse(history_evidence(self.db, "s", r))
        self.store.store.reject_visit("s", "legacy", 0, 2, "wrong")
        self.assertFalse(history_evidence(self.db, "s", "legacy"))

    def test_correction_demo_intervention_and_rejection_do_not_seed_navigation(self):
        from spatial import history_evidence

        r = "old"
        self.passage(r)
        self.log(r)
        self.db.execute(
            "insert into map_registration values('s','new','old',0,0,0,'[]')"
        )
        self.store.spatial.note("s", r, 0, "展台", 1, Pose(0, 0, 0), 500)

        def hint():
            return self.store.spatial.hint("s", "new", 0, "展台", Pose(0, 0, 0))

        self.assertIsNotNone(hint())
        self.label(r, interventions=1)
        self.assertIsNone(hint())
        self.assertFalse(self.store.edges("s"))
        self.label(r)
        self.assertTrue(history_evidence(self.db, "s", r, 2))
        self.db.execute("insert into demos(site,run) values('s','old')")
        self.assertFalse(history_evidence(self.db, "s", r, 2))
        self.assertIsNone(hint())
        self.assertFalse(self.store.edges("s"))
        self.db.execute("delete from demos")
        self.store.store.reject_visit("s", r, 0, 2, "wrong")
        self.assertFalse(history_evidence(self.db, "s", r, 2))
        self.assertFalse(self.store.edges("s"))

    def test_dense_conflict_favours_supported_detour_over_blocked_baseline(self):
        from route_grid import Costmap
        from trail import Mark
        import numpy as np

        grid = Costmap([(0, 0), (2, 1)])
        free = np.ones_like(grid.floor)
        block = np.zeros_like(free)
        block[grid.cell((1, 0))[::-1]] = True
        grid.attach_survey(free, block, "rev", None)

        def path(xy):
            return [Mark(i, Pose(x, y, 0), None) for i, (x, y) in enumerate(xy)]

        self.assertFalse(grid.supports_shortcut(path([(0, 0), (2, 0)])))
        self.assertTrue(grid.supports_shortcut(path([(0, 0), (1, 1), (2, 0)])))
        from dense_nav import align

        rows = [(i, i, 0, 0, [i, 0, 0, 20]) for i in range(3)]
        self.assertIsNone(
            align(
                [rows[0], (5, 4, 0, 0, [50, 10, 0, 30]), rows[1], rows[1], rows[2]],
                Pose(2, 0, 0),
            )[0]
        )

    def test_prefer_mapped_detour_when_short_chord_is_blocked(self):
        from route_grid import shortcut_decision

        self.assertEqual(
            shortcut_decision(4, 5, True, True, baseline_clear=False), "detour"
        )
        self.assertEqual(
            shortcut_decision(4, 5, True, False, baseline_clear=False),
            "endpoint_conflict",
        )

    def test_learning_prefers_repeatable_direction_only_and_can_revoke(self):
        import experience
        import os
        from unittest.mock import patch

        # Two competing links. Prefer slightly longer path via 2 only after
        # independent clean traversals. Never invent the reverse edge.
        for i, (a, b, d) in enumerate([(1, 3, 0.99), (3, 4, 1), (2, 4, 1)]):
            self.passage("base" + str(i), a, b, d)

        def pick():
            return self.store.spatial.return_path("s", 1, 4, "回起点", 3)

        for r in ("x", "y"):
            self.passage(r)
            self.log(r)
            self.label(r)
            if r == "x":
                self.assertEqual(pick(), [3, 4])
        self.assertEqual(pick(), [2, 4])
        self.assertEqual(
            experience.route_priors(self.db, "s")[(1, 2)]["runs"], ["x", "y"]
        )
        self.assertFalse(experience.route_priors(self.db, "s", "x"))
        self.assertFalse(experience.route_priors(self.db, "other"))
        self.assertFalse(self.store.spatial.return_path("s", 4, 1, "回起点", 3))
        self.assertFalse(self.store.spatial.return_path("s", 1, 4, "回起点", 1.98))
        with patch.dict(os.environ, LIGHTRUA_LEARNING="0"):
            self.assertEqual(pick(), [3, 4])
        self.label("x", exclude_learning=True)
        self.assertEqual(pick(), [3, 4])
        self.label("x")
        self.store.block("s", 1, 2, "blocked")
        self.assertEqual(pick(), [3, 4])
        self.assertFalse(experience.route_priors(self.db, "s"))
        self.store.clear("s")
        self.assertFalse(self.db.execute("select * from route_examples").fetchall())

    def test_failed_approach_and_cross_epoch_confirmation_are_not_learned(self):
        import experience

        run = "recovered"
        self.passage(run)
        self.store.append_events(
            "s",
            run,
            [
                dict(kind="start"),
                dict(kind="request", speed=[0.3, 0, 0]),
                dict(
                    kind="recovery_evidence",
                    step=0,
                    goal_epoch=1,
                    goal="展台",
                    strategy="scan_right",
                    effect="reacquired",
                    origin=vars(Pose(0, 0, 0)),
                    stamp=0.5,
                ),
                dict(
                    kind="verified",
                    step=0,
                    goal_epoch=2,
                    goal="展台",
                    task_kind="go",
                    node=5,
                ),
                dict(kind="finish"),
            ],
        )
        self.label(run)
        self.assertEqual(experience.review(self.db, "s", run), [])
        self.assertEqual(experience.route_review(self.db, "s", run), [])


class Supervision(unittest.TestCase):
    def test_resume_preserves_owner_history_without_reusing_old_tickets(self):
        import live
        import planner

        c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = live.Run(c)
        r.j = planner.Journey([dict(kind="go", goal="门旁椅子")], None)
        owner = r.bind_step()
        r.handoff.cancel()
        resumed = live.Run(c, r)
        again = resumed.bind_step()
        self.assertNotEqual(again.epoch, owner.epoch)
        self.assertIsNone(resumed.handoff.end(owner, True, False, {}, "stalled", 0, []))

    def test_reflection_treats_stop_and_true_verification_separately(self):
        events = [
            dict(kind="subgoal", goal_epoch=1, goal="A", step=0),
            dict(
                kind="execution_report",
                step=0,
                goal_epoch=1,
                state="overshot",
                stop=True,
            ),
            dict(kind="goal_interrupted", step=0, goal_epoch=1),
            dict(kind="subgoal", goal_epoch=2, goal="A", step=0),
            dict(
                kind="cloud",
                step=0,
                goal_epoch=2,
                effort="low",
                ms=3010,
                usage={"reasoning_tokens": 51},
            ),
            dict(kind="decision_prepared", step=0, goal_epoch=2, skill="navigate"),
            dict(kind="verified", node=4, step=0, goal_epoch=2),
            dict(kind="finish", step=1),
        ]
        s = harness.summary(events)
        self.assertEqual(
            [r["result"] for r in s["episodes"]], ["interrupted", "verified"]
        )
        self.assertEqual(s["episodes"][0]["state"], "overshot")
        self.assertEqual(s["episodes"][1]["node"], 4)
        self.assertEqual(
            (s["prepared"], s["low_ms"], s["thinking_tokens"]), (1, 3010, 51)
        )
        self.assertEqual(s["episodes"][0]["stops"], 1)

    def test_map_id_and_geometry_cannot_silently_switch_instances(self):
        from unittest.mock import patch
        import live
        import planner

        c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = live.Run(c)
        r.j = planner.Journey([dict(kind="go", goal="蓝椅子")], None)
        r.trail.bind(0)
        p = Pose(0, 0, 0)
        ray = dict(xy=[4, 0], inliers=3, source="aligned", bearing_deg=0)
        a = dict(ray, object_id="chair_a")
        b = dict(ray, object_id="chair_b")
        with (
            patch.object(c.db.spatial, "hint", return_value=ray),
            patch.object(c.db.store, "hint", side_effect=[a, b]),
        ):
            self.assertEqual(r.map_hint(p, 0)["object_id"], "chair_a")
            self.assertIsNone(r.map_hint(p, 0))
            self.assertIsNone(r.goal_estimate.xy)
        with (
            patch.object(c.db.spatial, "hint", return_value=ray),
            patch.object(c.db.store, "hint", return_value=dict(a, xy=[0, 6])),
        ):
            self.assertIsNone(r.map_hint(p, 0))


class FieldAudit(unittest.TestCase):
    def test_same_instruction_different_site_or_model_never_count_as_pairs(self):
        import audit_v4

        def sample(
            policy,
            site="A",
            setting="same",
            model="qwen4-max",
            collision=False,
            answer="success",
        ):
            start = dict(
                kind="start", model=model, reasoning_policy=policy, text="走到蓝门"
            )
            use = policy == "adaptive"
            return (
                site,
                [
                    start,
                    dict(
                        kind="cloud",
                        effort="low" if use else "none",
                        ms=2800 if use else 1300,
                    ),
                    dict(kind="finish"),
                ],
                dict(
                    task="straight",
                    setting=setting,
                    outcome=answer,
                    collision=collision,
                    interventions=0,
                ),
            )

        rows = [
            sample("none"),
            sample("none", answer="unknown"),
            sample("adaptive", site="B"),
            sample("adaptive", setting="different"),
            sample("adaptive", model="other"),
        ]
        self.assertEqual(audit_v4.reasoning_comparison(rows)["paired_groups"], 0)
        result = audit_v4.reasoning_comparison(
            rows + [sample("adaptive", collision=True)]
        )
        self.assertEqual(result["paired_groups"], 1)
        pair = result["groups"][0]
        self.assertEqual(pair["adaptive"]["clean_success"], 0)
        self.assertEqual(pair["adaptive"]["low_calls"], 1)
        self.assertEqual(pair["adaptive"]["collision"], 1)
        self.assertEqual(pair["none"]["reviewed"], 1)
        self.assertEqual(pair["none"]["median_cloud_ms"], 1300)

    def test_one_missing_visual_sample_does_not_break_a_moving_approach(self):
        m = harness.Monitor()
        for i in range(7):
            m.observe(
                0,
                i * 0.35,
                Pose(i * 0.22, 0, 0),
                0.4,
                (-1.0, 0),
                (500, 450) if i < 6 else None,
            )
            self.assertIsNone(m.review(i < 6))
        m.observe(0, 2.45, Pose(1.5, 0, 0), 0.4, (-0.9, 0), None)
        self.assertEqual(m.review(False), "deviating")


class DefaultPolicy(unittest.TestCase):
    def test_complex_branch_only_once_per_step_and_reason(self):
        import adapters
        import json
        import live
        import os
        import planner
        from unittest.mock import patch

        c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        run = live.Run(c)
        goal = dict(kind="go", goal="白门旁的椅子")
        run.j = planner.Journey([goal, dict(kind="go", goal="展厅")], None)
        reply = dict(
            output=[
                dict(
                    type="function_call",
                    name="observe",
                    arguments=json.dumps(
                        dict(
                            scene="大厅",
                            match=0,
                            action="navigate",
                            instruction="Go to the chair.",
                            evidence="在远处",
                        )
                    ),
                )
            ]
        )
        with (
            patch.dict(os.environ),
            patch("adapters.request_model", return_value=reply) as post,
        ):
            os.environ.pop("LIGHTRUA_QWEN_REASONING", None)
            self.assertEqual(
                adapters.effort("plan", dict(instruction="去找椅子，找不到就去窗边")),
                "low",
            )

            def inspect(**extra):
                run.ask(
                    "observe", dict(current=run.j.current, **extra), [adapters.sample()]
                )
                body = post.call_args.args[0]
                self.assertNotIn("_fast_path", str(body))
                return body["reasoning"]["effort"]

            self.assertEqual(inspect(), "none")
            self.assertEqual(inspect(候选消歧="同类目标"), "low")
            self.assertEqual(inspect(候选消歧="同类目标"), "none")
            run = live.Run(c, run)
            self.assertEqual(inspect(候选消歧="同类目标"), "none")
            self.assertEqual(
                inspect(候选消歧="同类目标", execution={"replan": {"attempt": 2}}),
                "low",
            )
            self.assertEqual(inspect(execution={"replan": {"attempt": 3}}), "none")
            run.j.index = run.telemetry.index = 1
            self.assertEqual(
                inspect(候选消歧="同类目标", correction="格式修正"), "none"
            )
            self.assertEqual(inspect(候选消歧="同类目标"), "low")
            run.j.confirmed = (1, 0)
            self.assertEqual(inspect(execution={"replan": {"attempt": 2}}), "none")
            self.assertEqual(post.call_count, 9)
            os.environ["LIGHTRUA_QWEN_REASONING"] = "none"
            self.assertEqual(adapters.effort("plan", {}), "none")

    def test_timeout_does_not_spend_more_thinking_or_leak_to_next_task(self):
        import adapters
        import live
        import httpx
        import json
        from unittest.mock import patch

        c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = True
        result = dict(
            output=[
                dict(
                    type="function_call",
                    name="plan",
                    arguments=json.dumps(dict(steps=[dict(kind="go", goal="展厅")])),
                )
            ]
        )
        with (
            patch("live.time.sleep"),
            patch(
                "adapters.request_model",
                side_effect=[httpx.ReadTimeout("slow"), result, result],
            ) as post,
        ):
            for _ in range(2):
                run = live.Run(c)
                run.ask("plan", {}, [adapters.sample()])
            self.assertEqual(
                [x.args[0]["reasoning"]["effort"] for x in post.call_args_list],
                ["low", "none", "low"],
            )
