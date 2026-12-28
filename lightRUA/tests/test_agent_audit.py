import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import agent_audit as audit


def e(kind, **args):
    return {"step": 1, "goal_epoch": 2, "goal_generation": 3, "kind": kind, **args}


class Audit(unittest.TestCase):
    def test_failed_scan_with_new_camera_sample_not_an_orphan_observation(self):
        counts = audit.metrics(
            [
                e("replan", strategy="scan_left"),
                e("replan_result", strategy="scan_left", success=False),
                e("recovery_evidence", strategy="scan_left", effect="failed"),
                e("verified"),
            ]
        )
        self.assertEqual(counts["unmatched_effect"], 0)
        self.assertEqual(counts["recovery_then_verified"], 0)
        self.assertEqual(counts["recovery_failed"], 1)

    def test_shared_direction_counts_only_following_translation_in_same_segment(self):
        events = [
            e("departure_shared"),
            e("request", speed=[0, 0, -0.5]),
            e("front_brake"),
            e("request", speed=[0.2, 0, 0]),
            e("departure_shared"),
            e("segment_end"),
            e("request", speed=[0.2, 0, 0]),
            e("departure_shared"),
            e("request", speed=[0.2, 0, 0], gap_ms=59),
            e("request", speed=[0.2, 0, 0], gap_ms=0, local_tracking=True),
            e("departure_flank"),
            e("recovery_switch"),
            e("approach_switch"),
        ]
        counts = audit.metrics(events)
        self.assertEqual(counts["departure_shared"], 3)
        self.assertEqual(counts["shared_then_requested"], 1)
        self.assertEqual(counts["control_gaps"], 1)
        self.assertEqual(counts["control_gap_ms"], 59)
        self.assertEqual(counts["local_tracking"], 1)
        for kind in ("departure_flank", "recovery_switch", "approach_switch"):
            self.assertEqual(counts[kind], 1)

    def test_front_retry_is_not_execution_and_does_not_cross_resume(self):
        events = [
            e("front_brake", stamp=1, level="stop", rejected=[0, 0, -0.7]),
            e("front_clear", stamp=1),
            e("front_replan", trigger=1),
            e("request", speed=[0, 0, 0]),
            e("resume"),
            e("request", speed=[0, 0, -0.3]),
            e("front_brake", stamp=2, level="stop", rejected=[0, 0, -0.7]),
            e("front_clear", stamp=2),
            e("front_replan", trigger=2),
            e("request", speed=[0, 0, -0.3]),
            e("request", speed=[0, 0, -0.3]),
            e("route_alignment", gain_deg=32),
            e("route_alignment", gain_deg=-5),
        ]
        counts = audit.metrics(events)
        self.assertEqual(counts["front_brake_pivot"], 2)
        self.assertEqual(counts["front_replan"], 2)
        self.assertEqual(counts["front_then_requested"], 1)
        self.assertEqual(counts["alignment_improved"], 1)

    def test_experience_loading_search_choices_and_view_adoption(self):
        events = [
            e("experience_loaded", attempts=3),
            e("registered_view", state="candidate"),
            e("registered_view", state="used"),
            e("search_choice", source="registered_view", degrees=-15),
            e("request", speed=[0, 0, -0.3]),
            e("request", speed=[0, 0, -0.1]),
            e("candidate_evidence", best={"x": 0.1}),
            e("search_choice", source="scan", degrees=20),
            e("candidate_evidence", best=None),
            e("registered_view", state="candidate"),
            e("verified"),
            e("registered_view", state="used"),
        ]
        m = audit.metrics(events)
        self.assertEqual(m["experience_attempts"], 3)
        self.assertEqual(m["experience_then_verified"], 1)
        self.assertEqual(m["view_used"], 2)
        self.assertEqual(m["view_candidate_used"], 1)
        self.assertEqual(m["search_source_registered_view"], 1)
        self.assertEqual(m["search_abs_degrees"], 35)
        self.assertEqual(m["search_then_requested"], 1)
        self.assertEqual(m["search_then_observed"], 2)
        self.assertEqual(m["search_then_candidate"], 1)

    def test_report_linkage_excludes_stale_and_duplicate_decisions(self):
        report = e("execution_report", report_id="1/1", status="needs_observation")
        resolve = e(
            "execution_resolution",
            report_id="1/1",
            status="candidate_seen",
            next_skill="navigate",
        )
        resume = e("plan_resumed", report_id="1/1", skill="navigate")
        matches = e("execution_commit", report_id="1/2", status="verified")
        run = [
            report,
            dict(resolve, report_id="0/1"),
            resolve,
            resolve,
            resume,
            e("rua_tool", skill="navigate", phase="started", execution="x"),
            dict(report, report_id="1/2"),
            matches,
            matches,
            e("verified"),
            matches,
        ]
        m = audit.metrics(run)
        self.assertEqual(m["reports_with_id"], 2)
        self.assertEqual(m["unmatched_report_events"], 4)
        self.assertEqual(m["reports_resolved"], 1)
        self.assertEqual(m["reports_committed"], 1)
        self.assertEqual(m["resolution_resumed"], 1)
        self.assertEqual(m["resumed_then_started"], 1)

    def test_capture_age_excludes_missing_and_reversed_clocks(self):
        observations = [
            e("candidate_evidence", t=5, stamp=2, best=0),
            e("candidate_evidence", t=8, stamp=1),
            e("candidate_evidence", t=4, stamp=5),
            e("candidate_evidence", t=None, stamp=6),
        ]
        self.assertEqual(audit.metrics(observations)["candidate_with_best"], 1)
        self.assertEqual(
            audit.age_summary(audit.frame_ages(observations)),
            {"candidate_evidence": dict(samples=2, median=5.0, max=7.0)},
        )

    def test_explore_loop_and_reacquisition_are_not_equivalent(self):
        plan = e(
            "skill_plan", skill="explore", plan=["explore", "observe_scene", "navigate"]
        )
        events = [
            plan,
            e("rua_tool", phase="started", execution="a", skill="explore"),
            e("request", speed=[0.3, 0, 0]),
            e("execution_report", status="needs_observation"),
            e(
                "rua_tool",
                phase="finished",
                execution="a",
                skill="explore",
                success=False,
            ),
            e("rua_tool", phase="started", execution="b", skill="observe_scene"),
            e(
                "rua_tool",
                phase="finished",
                execution="b",
                skill="observe_scene",
                success=True,
            ),
            plan,
            e("rua_tool", phase="started", execution="c", skill="explore"),
            e(
                "rua_tool",
                phase="finished",
                execution="c",
                skill="explore",
                success=True,
            ),
            e("skill_plan", skill="navigate"),
            e("rua_tool", phase="started", execution="d", skill="navigate"),
            e("verified"),
        ]
        m = audit.metrics(events)
        self.assertEqual(m["explore_started"], 2)
        self.assertEqual(m["explore_return_ok"], 1)
        self.assertEqual(m["explore_repeated"], 1)
        self.assertEqual(m["explore_to_navigate"], 1)
        self.assertEqual(m["explore_observed"], 1)
        self.assertEqual(m["reports_followed_by_observation"], 1)
        self.assertEqual(m["skill_unclosed"], 1)
        self.assertEqual(m["verified"], 1)

    def test_observation_and_interruption_have_distinct_effects(self):
        events = [
            e("execution_report", status="needs_observation"),
            e("rua_tool", phase="finished", skill="observe_scene", success=True),
            e("rua_tool", phase="finished", skill="observe_scene", success=True),
            e("verified"),
            e("rua_tool", phase="started", execution="x", skill="explore"),
            e("link_wait"),
            e(
                "rua_tool",
                phase="finished",
                execution="x",
                skill="explore",
                success=False,
            ),
        ]
        m = audit.metrics(events)
        self.assertEqual(m["reports_followed_by_observation"], 1)
        self.assertEqual(m["reports_then_verified"], 1)
        self.assertEqual(m["skill_unclosed"], 1)
        self.assertEqual(m["explore_reported_failed"], 1)
        self.assertEqual(m["explore_return_failed"], 0)

    def test_ranking_selection_is_not_history_use(self):
        rank = e("recovery_rank", before=["l", "r"], ranked=["r", "l"])
        action = e("replan", strategy="r")
        m = audit.metrics(
            [
                rank,
                action,
                action,
                dict(rank, scores={"r": 1}, source_runs={"r": ["q"]}),
                e("replan", strategy="l"),
            ]
        )
        self.assertEqual(m["rank_with_history"], 1)
        self.assertEqual(m["rank_changed_top_selected"], 1)
        self.assertEqual(m["rank_history_top_selected"], 0)

    def test_unmatched_actions_and_discontinuous_owners(self):
        for boundary in [
            e("resume"),
            e("finish"),
            e("verified"),
            e("subgoal"),
            e("goal_interrupted"),
        ]:
            events = [
                e("skill_plan", skill="navigate"),
                boundary,
                e("rua_tool", phase="started", execution="a", skill="navigate"),
            ]
            self.assertEqual(audit.metrics(events)["skill_selected_then_started"], 0)
        events = [
            e("replan", strategy="scan_left"),
            e("replan_result", strategy="scan_left", success=True),
            e(
                "recovery_evidence",
                strategy="scan_left",
                goal_generation=4,
                effect="reacquired",
            ),
            e("verified", goal_generation=4),
        ]
        m = audit.metrics(events)
        self.assertEqual(m["recovery_executed"], 1)
        self.assertEqual(m["recovery_reacquired"], 0)
        self.assertEqual(m["recovery_no_effect_record"], 1)
        self.assertEqual(m["unmatched_effect"], 1)

    def test_recovery_is_credited_only_to_last_attempt(self):
        events = [
            e("replan", strategy="scan_left"),
            e("replan_result", strategy="scan_left", success=True),
            e("recovery_evidence", strategy="scan_left", effect="new_view"),
            e("replan", strategy="scan_right"),
            e("replan_result", strategy="scan_right", success=True),
            e("recovery_evidence", strategy="scan_right", effect="reacquired"),
            e("verified"),
        ]
        m = audit.metrics(events)
        self.assertEqual(m["recovery_executed"], 2)
        self.assertEqual(m["recovery_reacquired"], 1)
        self.assertEqual(m["recovery_then_verified"], 1)
        self.assertEqual(m["recovery_no_effect_record"], 0)

    def test_path_requires_matching_owner_and_translation(self):
        path = e("route_applied", path_id="p", planner="ViewpointGuide")
        move = e("request", path_id="p", speed=[0.1, 0, 0])
        m = audit.metrics(
            [
                path,
                e("request", path_id="p", speed=[0, 0, 0.2]),
                dict(move, goal_epoch=3),
                path,
                move,
                move,
                e("segment_end"),
                move,
            ]
        )
        self.assertEqual(m["route_applied"], 2)
        self.assertEqual(m["route_translated"], 1)
        self.assertEqual(m["matched_path_translations"], 2)

    def test_summary_keeps_missing_and_unlabelled_separate(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.db"
            db = sqlite3.connect(path)
            db.executescript("""
              CREATE TABLE run_events(id INTEGER PRIMARY KEY,site,run,data);
              CREATE TABLE assessments(site,run,data);
            """)
            for site, label in [("A", "failed"), ("B", None)]:
                if label:
                    db.execute(
                        "INSERT INTO assessments VALUES (?,?,?)",
                        (site, "r", json.dumps(dict(outcome=label))),
                    )
                for ev in [
                    e("start", at="2026-12-26T17:00:00+08:00"),
                    e("request", speed=[0, 0.2, 0]),
                    e("rua_finished", task_success=True),
                    e("finish"),
                ]:
                    db.execute(
                        "INSERT INTO run_events(site,run,data) VALUES (?,?,?)",
                        (site, "r", json.dumps(ev)),
                    )
            db.execute(
                "INSERT INTO run_events(site,run,data) VALUES ('A','n',?)",
                (json.dumps(e("start", at="2026-12-26T17:10:00+08:00", build_id="B")),),
            )
            db.commit()
            db.close()
            original = path.read_bytes()
            report = audit.read(path)
            self.assertEqual(original, path.read_bytes())
            self.assertEqual(report["summary"]["runs"], 3)
            self.assertEqual(report["summary"]["moving"], 2)
            self.assertEqual(report["summary"]["field_unlabelled"], 1)
            self.assertEqual(report["summary"]["completion_disputed"], 1)
            self.assertEqual(report["summary"]["moving_without_progress"], 2)
            self.assertEqual(report["summary"]["missing_build"], 2)
            self.assertEqual(audit.read(path, build="B")["summary"]["moving"], 0)
            self.assertEqual(audit.read(path, build="unknown")["summary"]["runs"], 0)
            self.assertEqual(
                audit.read(path, site="B")["summary"]["completion_disputed"], 0
            )

    def test_missing_database_never_created(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "missing.db"
            with self.assertRaises(sqlite3.OperationalError):
                audit.read(path)
            self.assertFalse(path.exists())
