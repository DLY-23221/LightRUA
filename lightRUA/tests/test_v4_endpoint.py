"""Regression of the Dec 25 near-stop handoff, using a different object and room."""

import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import harness
import instance
import navigation
from planner import Places
from trail import Pose
import test_parked_goal
from test_instance_review import patch_frame


class Integration(unittest.TestCase):
    def test_door_leaf_is_not_a_different_color_or_side(self):
        def check(description):
            return navigation.reference_conflict(
                "去白门左侧的展架跟前",
                dict(
                    semantic=True,
                    target_visible=True,
                    action="navigate",
                    target_identity=description,
                ),
            )

        self.assertIsNone(check("展架位于白色双门左侧紧邻的白墙墙脚"))
        self.assertTrue(check("展架位于白色双门右侧"))
        self.assertTrue(check("展架位于蓝色双门左侧"))

    def test_real_hint_does_not_discard_symbolic_plan(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "places.db"
            db = Places(path)
            self.addCleanup(db.close)
            p = Pose(0, 0, 0)
            db.spatial.note("s", "r", 1, "椅子", 1, p, 450)
            key = (
                "s",
                "r",
                1,
                1,
                0,
                "椅子",
                harness.revision(db.db, "s"),
                (),
                "go",
                None,
            )
            result = harness.prepare(path, key, p)
            self.assertTrue(result["hint"])
            self.assertEqual(result["plans"]["navigate"], ["navigate"])
            reader = harness.Latest()
            reader.publish(reader.reserve(key, 1, p), result)
            newer = key[:6] + (key[6] + 1, ("map",)) + key[8:]
            self.assertIsNone(reader.get(newer, 10, p))
            self.assertEqual(reader.symbolic(newer), result["plans"])
            self.assertIsNone(reader.symbolic(newer[:4] + (1,) + newer[5:]))
            self.assertIsNone(reader.symbolic(newer[:-1] + (22,)))
            reader.close()
            self.assertIsNone(reader.symbolic(newer))

    def setUp(self):
        self.f = f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)

    def approach(self, scale=1):
        f = self.f
        r = f.r
        r.j.current["goal"] = "去白门旁的蓝色展架跟前"
        r.growth_origin = Pose(0, 0, 0)
        r.watch_visual = True
        r.growth = g = instance.Growth.start(patch_frame(8, 108), 482, 500)
        start = time.monotonic() - 4.4
        for i, h in enumerate([8, 10, 12, 13, 15, 17, 19, 21, 24, 27, 34]):
            t = start + i * 0.4
            pic = patch_frame(h, 104 + h)
            # Calibrate synthetic odometry to the decoded (JPEG + morphology) height.
            (patch,) = list(g.components(pic, g.seed[3]))
            d = 1.3 * (37 / patch[0][2] - 1) * scale
            r.approach_frames.append((0, r.trail.generation, t, Pose(4 - d, 0, 0), pic))
            r.check_growth(t, pic)
        f.pic = patch_frame(37, 141)
        self.assertTrue(r.parked_goal())
        return r

    def test_motion_estimate_needs_continuity_and_a_unique_aligned_stop(self):
        r = self.approach()
        g = r.growth
        p = g.motion_projection(self.f.pic, self.f.pose)
        self.assertAlmostEqual(p.range_m, 1.3, delta=0.16)
        self.assertIsNone(g.motion_projection(patch_frame(37, 141, 250), self.f.pose))
        self.assertIsNone(g.motion_projection(self.f.pic, Pose(4, 0, 1)))
        g.lost = True
        self.assertIsNone(g.motion_projection(self.f.pic, self.f.pose))

    def test_scale_progress_on_flat_model_pixels_cannot_certify_a_visit(self):
        m = harness.Monitor()
        for i, h in enumerate([12, 13, 15, 17, 20]):
            v = m.observe(
                1, i * 0.4, Pose(i * 0.2, 0, 0), 0.4, None, [500, 486], height=h
            )
        self.assertEqual(v["state"], "approaching")
        self.assertIsNone(m.review(True))
        self.assertEqual(
            m.observe(2, 3, Pose(1, 0, 0), 0.4, None, None, height=21)["state"],
            "uncertain",
        )

    def test_large_travel_does_not_prove_close_range(self):
        r = self.approach(2.5)
        self.assertIsNone(r.growth.motion_projection(self.f.pic, self.f.pose))

    def run_stop(self, answers):
        f = self.f
        r = self.approach()
        seen = []

        def ask(name, ctx, images):
            self.assertEqual(name, "inspect_endpoint")
            self.assertTrue(ctx.get("identity_only"))
            seen.append(ctx.get("detail_x"))
            return dict(
                same_visible=answers[len(seen) - 1],
                target_x=482,
                base_y=650,
                evidence="展架",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("unexpected motion")),
            patch.object(
                r, "execute_turn", side_effect=AssertionError("unexpected pivot")
            ),
        ):
            r.execute()
        return r, seen, list(f.c.db.events(f.c.site, r.trail.id))

    def test_first_negative_changes_skill_and_two_fresh_matches_recover(self):
        r, seen, events = self.run_stop([False, True, True])
        self.assertTrue(r.j.done)
        self.assertIsNone(seen[0])
        self.assertIsNotNone(seen[1])
        self.assertEqual(len(seen), 3)
        self.assertTrue(
            any(
                e["kind"] == "rua_tool" and e["skill"] == "inspect_detail"
                for e in events
            )
        )
        self.assertTrue(
            any(
                e["kind"] == "endpoint_recovery" and e["result"] == "aligned"
                for e in events
            )
        )

    def test_unresolved_conflict_does_not_claim_success_or_unlock_motion(self):
        r, seen, events = self.run_stop([False, False])
        self.assertFalse(r.j.done)
        self.assertTrue(r.parked_goal())
        self.assertEqual(len(seen), 2)
        self.assertIsNotNone(seen[1])
        self.assertFalse(any(e["kind"] in ("verified", "request") for e in events))

    def test_second_frame_negation_needs_two_new_matches(self):
        r, seen, events = self.run_stop([True, False, True, True])
        self.assertTrue(r.j.done)
        self.assertEqual(len(seen), 4)
        self.assertIsNotNone(seen[2])
        self.assertEqual([e["kind"] for e in events].count("verified"), 1)
        self.assertEqual(harness.summary(events)["detail_recovered"], 1)

    def test_authority_report_distinguishes_attempts_and_verified_outcomes(self):
        events = [
            dict(kind="preparation_requested"),
            dict(kind="endpoint_policy", source="semantic"),
            dict(kind="endpoint_policy", source="motion_scale"),
            dict(kind="endpoint_recovery", result="planned", step=0, goal_epoch=1),
            dict(kind="endpoint_recovery", result="aligned", step=0, goal_epoch=1),
            dict(kind="verified", step=1, goal_epoch=2),
        ]
        counts = harness.summary(events)
        self.assertEqual(counts["prepared_requests"], 1)
        self.assertEqual(counts["prepared"], 0)
        self.assertEqual(counts["local_range"], 1)
        self.assertEqual(counts["cloud_range"], 1)
        self.assertEqual(counts["detail_recovered"], 0)

    def test_visible_foreground_dispatch_has_a_grounded_action(self):
        from skill_tree import SkillTree

        tree = SkillTree()
        self.addCleanup(tree.close)
        self.assertEqual(tree.choose(4, visible=True), "navigate")
        self.assertEqual(tree.board.plan, ["navigate"])

    def test_recovery_request_includes_current_detail_without_revealing_position_hint(
        self,
    ):
        import json
        from planner import decide

        args = dict(same_visible=True, target_x=482, base_y=650, evidence="展架")
        data = dict(
            output=[
                dict(
                    type="function_call",
                    name="inspect_endpoint",
                    arguments=json.dumps(args),
                )
            ]
        )
        with patch("adapters.request_model", return_value=data) as ask:
            self.assertEqual(
                decide(
                    "inspect_endpoint",
                    dict(identity_only=True, current_only=True, detail_x=480),
                    [patch_frame(37, 141)],
                ),
                args,
            )
        payload = ask.call_args.args[0]
        self.assertNotIn("detail_x", str(payload))
        self.assertEqual(
            sum(
                item["type"] == "input_image" for item in payload["input"][0]["content"]
            ),
            2,
        )
        self.assertEqual(payload["reasoning"]["effort"], "none")

    def test_no_auxiliary_solver_dependency_on_unreadable_map(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            w = harness.Latest()
            self.addCleanup(w.close)
            k = ("s", "r", 1, 1, 0, "展架", 1, (), "go", None)
            w.submit(k, 1, Pose(0, 0, 0), Path(d) / "missing")
            for i in range(100):
                if w.symbolic(k):
                    break
                time.sleep(0.01)
            self.assertEqual((w.symbolic(k) or {}).get("navigate"), ["navigate"])
            self.assertIsNone(w.get(k, 1, Pose(0, 0, 0)))
