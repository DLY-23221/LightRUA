"""Runtime evidence must change an eligible decision without certifying a visit."""

import math
import json
import unittest
from unittest.mock import patch

import harness
from trail import Pose
import test_recovery_plan


class Evidence(unittest.TestCase):
    def test_bearing_only_progress_uses_parallax_without_box(self):
        m = harness.Monitor()
        for i, y in enumerate((-1, -0.45, 0.12, 0.7)):
            x = 500 + 10 * math.degrees(math.atan2(y, 3))
            row = m.observe(
                "a", i * 0.4, Pose(0, y, 0), 0.4, None, [x, 520], source="unknown"
            )
        self.assertIsNotNone(row["distance_m"])
        self.assertAlmostEqual(row["distance_m"], math.hypot(3, 0.7), delta=0.08)
        self.assertEqual(row["estimate_source"], "opos")
        self.assertIsNone(
            m.observe("b", 2, Pose(0, 1, 0), 0.4, None, [665, 400])["distance_m"]
        )

    def test_front_on_approach_uses_scale_only_on_continuous_track(self):
        m = harness.Monitor()
        for i in range(6):
            x = i * 0.24
            row = m.observe(
                "a", i * 0.4, Pose(x, 0, 0), 0.5, None, [500, 650], height=140 / (2 - x)
            )
        self.assertIsNotNone(row["distance_m"])
        self.assertAlmostEqual(row["distance_m"], 0.8, delta=0.08)
        self.assertEqual(row["state"], "approaching")
        self.assertEqual(row["estimate_source"], "scale")
        self.assertIsNone(
            m.observe("a", 2.4, Pose(1.45, 0, 0), 0.5, None, None)["distance_m"]
        )

    def test_pacing_uses_consistent_closing_rate_before_fixed_image_threshold(self):
        m = harness.Monitor()
        for i, h in enumerate([45, 48, 51, 56, 59, 68, 77, 85, 99]):
            m.observe(
                "a",
                0.4 * i,
                Pose(0.23 * i, 0, 0),
                0.5,
                None,
                [500, 540 + 9 * i],
                height=h,
            )
        self.assertLess(m.approach_factor(3.7, 0), 1)
        self.assertGreaterEqual(m.approach_factor(3.7, 0), 0.5)
        m.observe(
            "a",
            3.6,
            Pose(2.1, 0, 0),
            0.5,
            None,
            [500, 650],
            height=114,
            source="conflict",
        )
        self.assertEqual(m.approach_factor(3.9, 0), 1)

    def test_bottom_exit_of_a_closing_track_gets_a_second_look_not_a_visit(self):
        for end_source in ["unknown", "conflict"]:
            m = harness.Monitor()
            for i in range(7):
                m.observe(
                    1,
                    0.35 * i,
                    Pose(0.2 * i, 0, 0),
                    0.5,
                    None,
                    [510, 570 + 45 * i],
                    height=120 / (2.0 - 0.2 * i),
                )
            for i in range(7, 9):
                row = m.observe(
                    1, 0.35 * i, Pose(0.2 * i, 0, 0), 0.5, None, None, source=end_source
                )
                self.assertIsNone(row["distance_m"])
                if i == 7:
                    self.assertIsNone(m.review(False))
            self.assertEqual(
                m.review(False), "edge_lost" if end_source == "unknown" else None
            )
            self.assertIsNone(m.review(True))

    def test_distant_parallel_rays_do_not_imply_range_or_endpoints(self):
        m = harness.Monitor()
        for i in range(10):
            row = m.observe("a", i * 0.4, Pose(i * 0.2, 0, 0), 0.5, None, [500, 430])
            self.assertIsNone(row["distance_m"])
        self.assertIsNone(m.review(True))
        for i in range(10):
            row = m.observe(
                "a", 5 + i * 0.4, Pose(i * 0.2, 0, 0), 0.5, None, [500, 430], height=65
            )
            self.assertIsNone(row["distance_m"])

    def test_conflicting_evidence_cannot_fall_back_to_fabricated_distance(self):
        m = harness.Monitor()
        for i, y in enumerate((-1, -0.45, 0.12, 0.7)):
            x = 500 + 10 * math.degrees(math.atan2(y, 3))
            row = m.observe(
                "a", i * 0.4, Pose(0, y, 0), 0.4, None, [x, 520], source="conflict"
            )
            self.assertIsNone(row["distance_m"])

    def test_direction_is_available_without_triangulation_only_for_recent_consistent_observations(
        self,
    ):
        m = harness.Monitor()
        for i in range(3):
            row = m.observe("a", i * 0.4, Pose(i * 0.1, 0, 0), 0.2, None, [730, 500])
        self.assertIsNone(row["distance_m"])
        self.assertAlmostEqual(m.direction("a", 1, Pose(0.3, 0, 0)), -23)
        for key, t, x in [("b", 1, 0), ("a", 10, 0.1), ("a", 1, 2)]:
            self.assertIsNone(m.direction(key, t, Pose(x, 0, 0)))
        m.observe("a", 1.2, Pose(0.3, 0, 0), 0.2, None, None, source="conflict")
        self.assertIsNone(m.direction("a", 1.3, Pose(0.3, 0, 0)))

    def test_search_can_reassess_blind_spin_but_not_quarter_turn(self):
        m = harness.SearchProgress()
        a = [m.update(i * 0.4, Pose(0, 0, i * 0.32), False) for i in range(25)]
        self.assertFalse(any(a[:12]))
        self.assertTrue(any(a))
        self.assertEqual(m.evidence["reason"], "blind_rotation")

    def test_accounting_separates_proposals_from_changed_decisions(self):
        import audit_v4

        counts = audit_v4.metrics(
            [
                dict(kind="progress_check", state="uncertain", distance_m=None),
                dict(
                    kind="progress_check",
                    state="on_track",
                    distance_m=1.2,
                    range_source="opos",
                ),
                dict(kind="skill_proposal", available=False),
                dict(
                    kind="recovery_rank",
                    allowed=["scan_right"],
                    before=["scan_left", "scan_right"],
                    ranked=["scan_right", "scan_left"],
                ),
            ]
        )
        self.assertEqual(counts["progress_checks"], 2)
        self.assertEqual(counts["range_opos"], 1)
        self.assertEqual(counts["range_missing"], 1)
        self.assertEqual(counts.get("ranking_changed", 0), 0)

    def test_long_history_and_partial_logs_are_auditable(self):
        rows = harness.summary(
            [
                dict(kind="progress_check", state="uncertain", distance_m=None),
                dict(
                    kind="progress_check",
                    state="uncertain",
                    distance_m=None,
                    search_gate="active",
                    overlap=True,
                ),
                dict(kind="progress_review", state="search_detour"),
            ]
        )
        self.assertEqual(
            (
                rows["checks"],
                rows["missing_distance"],
                rows["coverage_active"],
                rows["overlaps"],
                rows["reviews"],
            ),
            (2, 2, 1, 1, 1),
        )

    def test_replay_does_not_fill_gaps_with_stale_poses(self):
        from audit_v4 import replay_search

        rows = [
            dict(kind="progress_check", step=0, stamp=float(i), requested_mps=0.4)
            for i in range(3)
        ]
        samples = [dict(t=0.97, x=0, y=0, yaw=0)]
        rows[2]["pose"] = dict(x=1, y=1, yaw=0)
        out = replay_search(rows, samples)
        self.assertEqual(out["missing_pose"], 1)
        self.assertEqual(out["paired"], 2)

    def test_detector_proposals_do_not_select_an_instance_before_grounding(self):
        import vocabulary as v

        class Model:
            def detect(self, *args):
                return [
                    dict(label="chair", score=0.6, box=[x, 250, x + 100, 500])
                    for x in (90, 510)
                ]

        found = v.detect_subjects(Model(), b"", dict(current=dict(goal="椅子")))
        self.assertFalse(found)
        self.assertEqual(found.reason, "ambiguous")
        obs = dict(
            target_x=560, base_y=505, target_consistent=True, target_visible=True
        )
        self.assertEqual(
            v.bind_detected(obs, found)["target_box"], [510, 250, 610, 500]
        )
        bad = dict(obs, target_consistent=False)
        self.assertEqual(v.bind_detected(bad, found), bad)
        hidden = dict(obs, target_visible=False)
        self.assertEqual(v.bind_detected(hidden, found), hidden)


class Decision(unittest.TestCase):
    def setUp(self):
        self.f = f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)

    def test_scans_at_other_sites_do_not_force_a_restart_here(self):
        f = self.f
        f.r.replans = [(1, Pose(i, 3, 0), "scan_left") for i in range(3)]
        self.assertTrue(f.run_recovery("找目标"))
        self.assertEqual(f.actions, ["turn"])

    def test_restart_does_not_disable_scans_in_a_different_place(self):
        f = self.f
        f.r.replans = [(1, Pose(4, 3, 0), "restart_leg")]
        self.assertTrue(f.run_recovery("找目标"))
        self.assertEqual(f.actions, ["turn"])

    def test_ranking_does_not_promote_retreat_over_scans(self):
        h = harness.RecoveryHistory()
        for a in (0.61, -0.61):
            h.seen(1, Pose(0, 0, a))
        self.assertEqual(
            h.rank(1, Pose(0, 0, 0), 0, ["scan_left", "scan_right", "retreat"])[-1],
            "retreat",
        )

    def test_survey_scans_when_only_local_hint_is_already_in_view(self):
        from types import SimpleNamespace

        f = self.f
        r = f.r
        cue = dict(source="survey_view", bearing_deg=-117, observations=2)
        with (
            patch.object(f.c, "scan", SimpleNamespace(rev="v")),
            patch.object(f.c.db.store, "survey_hint", return_value=cue),
            patch(
                "harness.lookup",
                return_value=dict(source="local", bearing_deg=-8, observations=2),
            ),
        ):
            self.assertEqual(r.look_direction(Pose(1, 0, 0), 0), (-40, "survey_view"))
            self.assertIsNone(r.goal_estimate.progress((1, 0, r.j.current["goal"])))

    def test_position_only_does_not_disable_recovery_from_visible_area_history(self):
        f = self.f
        r = f.r
        key = (1, 0, r.j.current["goal"])
        r.recovery_history.seen(key, Pose(0.9, 0, 0.61))
        with patch.object(
            r, "map_hint", return_value={"observer": [2, 0], "source": "local"}
        ):
            self.assertTrue(f.run_recovery("视野丢失"))
        self.assertLess(f.yaw, 0)

    def test_motion_coverage_avoids_entering_a_previously_searched_sector(self):
        h = harness.RecoveryHistory()
        key = (1, 0, "设备")
        self.assertTrue(hasattr(h, "survey"))
        for i in range(12):
            self.assertFalse(h.survey(key, Pose(0.2 * i, 0, 0.6), i * 0.4))
        self.assertEqual(
            h.rank(key, Pose(1, 0, 0), 0, ["scan_left", "scan_right"])[0], "scan_right"
        )
        self.assertTrue(h.survey(key, Pose(1, 0, 0.6), 10))
        self.assertFalse(h.survey((1, 1, "设备"), Pose(1, 0, 0.6), 11))

    def test_blind_backtrack_triggers_reassessment_only_when_repeated(self):
        m = harness.SearchProgress()
        self.assertTrue(hasattr(m, "overlap"))
        hits = [
            m.update(i * 0.4, Pose(0.2 * i, 0, 0), False, overlap=i > 2)
            for i in range(14)
        ]
        self.assertFalse(any(hits[:7]))
        self.assertTrue(any(hits))


class Memory(unittest.TestCase):
    def setUp(self):
        from planner import Places

        p = Places(":memory:")
        self.addCleanup(p.close)
        self.p = p
        db = self.db = p.db
        db.execute(
            "CREATE TABLE scan_observations(rev TEXT, frame INTEGER, fix TEXT, samples TEXT,PRIMARY KEY(rev,frame))"
        )
        for trip, dx in [("past", 4), ("now", 0)]:
            for i in range(3):
                key = p.add_frame(
                    "S",
                    trip,
                    Pose(i, 0, 0),
                    "place" if i == 2 else "sample",
                    11 if i == 2 else None,
                    b"x",
                )

                db.execute(
                    "INSERT INTO scan_observations VALUES('v1',?,?,'[]')",
                    (key, json.dumps([i + dx, 1, 0, 21])),
                )
        db.execute(
            """INSERT INTO object_visits VALUES('S','past',0,'id','前往接待台',11,'null','[[0,0]]','[2,0]',0,'2026')"""
        )

    def test_survey_can_direct_attention_without_object_depth(self):
        self.assertTrue(hasattr(self.p.store, "survey_hint"))
        cue = self.p.store.survey_hint(
            "S", "now", "去接待台", Pose(2, 0, math.pi / 2), "v1"
        )
        self.assertAlmostEqual(cue["bearing_deg"], -90)
        self.assertNotIn("xy", cue)
        self.assertNotIn("object_id", cue)
        self.assertNotIn("observer", cue)
        for goal, version in [("去接待台", "v2"), ("去办公室", "v1")]:
            self.assertIsNone(
                self.p.store.survey_hint("S", "now", goal, Pose(2, 0, 0), version)
            )
        self.db.execute("insert into demos(site,run) values('S','past')")
        self.assertIsNone(
            self.p.store.survey_hint("S", "now", "去接待台", Pose(2, 0, 0), "v1")
        )

    def test_negative_feedback_requires_same_view_not_global_left_bias(self):
        from atlas import Transform
        import experience

        frames = {"past": Transform()}

        def scores():
            return experience.scores(
                self.db, "S", "now", "接待台", Pose(0, 0, 0), frames
            )[0]

        for e in [
            dict(kind="start"),
            dict(
                kind="recovery_evidence",
                strategy="scan_left",
                goal="接待台",
                effect="new_view",
                visible=False,
                origin=dict(x=0, y=0, yaw=0),
                view=dict(x=0, y=0, yaw=0.61),
            ),
            dict(kind="finish"),
        ]:
            self.p.store.ingest("S", "past", e)
        self.assertLess(scores()["scan_left"], 0)
        frames["past"] = Transform(yaw=2)
        self.assertFalse(scores())
        frames["past"] = Transform()
        self.db.execute("insert into demos(site,run) values('S','past')")
        self.assertFalse(scores())

    def test_background_cannot_evict_current_skill(self):
        w = harness.Latest()
        self.addCleanup(w.close)
        for i in range(2):
            key = ("s", "r", 1, i, 0, "站" + str(i), 4, (), "go", None)
            if i == 0:
                current = key
            ticket = w.reserve(key, 1, Pose(0, 0, 0))
            w.publish(ticket, dict(plans={"navigate": ["navigate"]}))
        self.assertEqual(w.symbolic(current), {"navigate": ["navigate"]})
        self.assertIsNone(w.get(current, 2, Pose(0, 0, 0)))

    def test_position_only_does_not_mask_registered_metric_memory(self):
        from types import SimpleNamespace

        saved = dict(
            xy=(3, 4), observer=[2, 3], bearing_deg=30, inliers=2, object_id="id"
        )
        ray = dict(observer=[4, 1], source="local")
        result = harness.lookup(
            SimpleNamespace(hint=lambda *a: ray),
            SimpleNamespace(hint=lambda *a: saved),
            "s",
            "r",
            0,
            "展架",
            Pose(0, 0, 0),
        )
        self.assertEqual(result.get("xy"), saved["xy"])
        self.assertEqual(result["observer"], saved["observer"])
