"""The identity of a visible instance must survive disagreement about distance."""

import json
import time
import unittest
from unittest.mock import patch

import planner
import test_parked_goal


def evidence(proximity, same=True, x=520, y=690):
    return dict(
        same_visible=same,
        proximity=proximity,
        target_x=x,
        base_y=y,
        evidence="蓝色展架与左侧地标相邻",
    )


class StopEvidence(unittest.TestCase):
    def setUp(self):
        f = self.f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = f.r
        self.r.park_goal("test")
        self.calls = []

    def test_audit_separates_identity_from_distance(self):
        from audit_qwen import review_stats

        log = [dict(kind="near_brake", step=0)]
        for p in ("distant", "near"):
            log.append(
                dict(kind="cloud", step=0, tool="inspect_endpoint", answer=evidence(p))
            )
        stats = review_stats(log)
        self.assertEqual(stats["identity_only"], 0)
        self.assertEqual(stats["split_observation"], 2)
        self.assertEqual(stats["mixed"], 1)

    def test_schema_prevents_endpoint_action_or_verdict(self):
        args = dict(evidence("distant"), action="arrived", near_same=True)
        data = dict(
            output=[
                dict(
                    type="function_call",
                    name="inspect_endpoint",
                    arguments=json.dumps(args),
                )
            ]
        )
        with patch("adapters.request_model", return_value=data):
            obs = planner.decide(
                "inspect_endpoint", dict(current_only=True, separate_identity=True), []
            )
        self.assertEqual(obs, evidence("distant"))

    def run_stop(self, *answers):
        answers = iter(answers)
        f, r = self.f, self.r

        def ask(name, ctx, images):
            self.calls.append(ctx)
            self.assertEqual(name, "inspect_endpoint")
            self.assertTrue(ctx.get("separate_identity"))
            return next(answers)

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("motion")),
            patch.object(r, "execute_turn", side_effect=AssertionError("pivot")),
        ):
            return r.execute()

    def test_distant_is_still_the_same_target(self):
        with patch.object(self.r, "ask", return_value=evidence("distant")):
            obs, _ = self.r.read_endpoint(
                "前往蓝色展架附近",
                "蓝色展架",
                self.f.pose,
                time.monotonic(),
                self.f.pic,
                None,
                None,
            )
        self.assertTrue(obs["target_visible"])
        self.assertTrue(obs["target_consistent"])
        self.assertEqual(obs["action"], "ambiguous")
        self.assertEqual(obs["proximity"], "distant")

    def test_detail_recovery_runs_after_distance_dispute_then_needs_fresh_view(self):
        self.run_stop(evidence("distant"), evidence("near"), evidence("near"))
        self.assertTrue(self.r.j.done)
        self.assertEqual([x.get("detail_x") for x in self.calls], [None, 520, None])
        log = self.f.c.db.events(self.f.c.site, self.r.trail.id)
        self.assertEqual(
            [e["result"] for e in log if e["kind"] == "endpoint_recovery"],
            ["planned", "aligned"],
        )
        self.assertEqual(sum(e["kind"] == "verified" for e in log), 1)

    def test_recovery_report_matches_its_commit(self):
        r = self.r
        token = r.bind_step()
        report = r.handoff.end(
            token, False, True, {}, "approaching", 2, [], stamp=time.monotonic() - 1
        )
        r.record("execution_report", **report)
        self.run_stop(evidence("distant"), evidence("near"), evidence("near"))
        log = self.f.c.db.events(self.f.c.site, r.trail.id)
        events = [
            e
            for e in log
            if e["kind"]
            in {"execution_resolution", "endpoint_recovery", "execution_commit"}
        ]
        self.assertEqual(
            [e.get("status") or e.get("result") for e in events],
            ["needs_recovery", "planned", "aligned", "verified"],
        )
        self.assertEqual({e.get("report_id") for e in events}, {report["report_id"]})
        import agent_audit

        audit = agent_audit.metrics(log)
        self.assertEqual(audit["detail_verified"], 1)
        self.assertEqual(audit["detail_aligned"], 1)

    def test_reference_observation_never_loses_identity_to_distance(self):
        f, r = self.f, self.r
        r.park_check = None
        r.stops = 1
        r.approach_frames.append(
            (0, f.track.generation, 4, type(f.pose)(3.3, 0, 0), b"reference")
        )
        with (
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "ask", return_value=evidence("distant")) as model,
        ):
            obs = r.endpoint_candidate(
                dict(action="help", target_visible=False),
                f.pose,
                f.track.generation,
                5,
                f.pic,
                False,
            )
        self.assertTrue(model.call_args.args[1]["separate_identity"])
        self.assertEqual(obs["action"], "ambiguous")
        self.assertTrue(obs["target_visible"] and obs["target_consistent"])
        self.assertEqual(obs["proximity"], "distant")
        self.assertFalse(r.j.done)

    def test_distance_dispute_cannot_create_arrival(self):
        self.run_stop(evidence("uncertain"), evidence("distant"))
        self.assertFalse(self.r.j.done)
        self.assertTrue(self.r.parked_goal())
        self.assertEqual(len(self.calls), 2)

    def test_visibility_survives_pending_range_in_candidate_memory(self):
        self.run_stop(evidence("uncertain"), evidence("distant"))
        r = self.r
        key = (r.j.index, self.f.track.generation, r.j.current["goal"])
        row = r.candidates.summary(key)
        self.assertTrue(row["best"])
        self.assertEqual(row["best"]["identity"], "蓝色展架")
        self.assertFalse(row["rejected"])
        self.assertFalse(r.j.done)

    def test_unlocated_identity_uses_full_view_recovery_instead_of_a_vote(self):
        self.run_stop(evidence("absent", False, 0, 0), evidence("absent", False, 0, 0))
        self.r.flush()
        events = self.f.c.db.events(self.f.c.site, self.r.trail.id)
        self.assertEqual(
            [e["result"] for e in events if e["kind"] == "endpoint_recovery"],
            ["planned", "unresolved"],
        )
        self.assertIn("endpoint_dispute", self.calls[1])
        self.assertNotIn("detail_x", self.calls[1])
        self.assertFalse(self.r.j.done)

    def test_detail_cannot_replace_lost_local_range_with_semantic_claim(self):
        r = self.r
        now = time.monotonic()
        r.local_range_stamp = now - 2
        detail = (now - 1, self.f.pose, self.f.track.generation, 520)
        with patch.object(r, "ask", side_effect=AssertionError("distance vote")):
            obs, _ = r.read_endpoint(
                "前往蓝色展架附近",
                "蓝色展架",
                self.f.pose,
                now,
                self.f.pic,
                None,
                detail,
            )
        self.assertEqual(obs["action"], "ambiguous")
        self.assertFalse(r.j.done)

    def test_unrelated_instance_never_credited(self):
        self.run_stop(evidence("near", False), evidence("near", False))
        self.assertFalse(self.r.j.done)

    def test_two_fresh_combined_answers_no_third_vote(self):
        self.run_stop(evidence("near"), evidence("near"))
        self.assertTrue(self.r.j.done)
        self.assertEqual(len(self.calls), 2)
