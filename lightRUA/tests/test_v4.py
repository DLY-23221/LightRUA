import unittest as ut


class Baseline(ut.TestCase):
    def test_cancel_and_no_request(self):
        from audit_v4 import metrics

        m = metrics(
            [dict(kind="cloud_cancel"), dict(kind="cloud", error="Timeout", ms=17)]
        )
        self.assertEqual(
            (m["cloud_cancel"], m["cloud_error"], m["moving"], m["cloud_ms"]),
            (1, 1, 0, 17),
        )

    def test_outcome_is_distinct(self):
        from audit_v4 import metrics

        m = metrics(
            [
                dict(kind="request", speed=[0, 0, 1]),
                dict(kind="replan_result", success=True),
                dict(kind="replan_result", success=True),
                dict(kind="verified"),
            ]
        )
        self.assertEqual((m["moving"], m["retry"], m["verified_after"]), (1, 1, 1))


class Identity(ut.TestCase):
    goal = "向右转后去白色大门左侧的红色灭火器"

    def test_relation(self):
        from navigation import reference_conflict

        def conflict(name):
            return reference_conflict(
                self.goal,
                dict(
                    semantic=True,
                    target_identity=name,
                    action="navigate",
                    target_visible=True,
                ),
            )

        for name in [
            "白门右边的灭火器",
            "灭火器在木柱下，背景中可见白门",
            "白门旁的木箱，灭火器远离白门",
            "白门旁的灭火器",
        ]:
            self.assertTrue(conflict(name), name)
        self.assertFalse(conflict("右边的白色双开门左下方的灭火器"))

    def test_candidates(self):
        from harness import Candidates

        c = Candidates()
        k = (2, 3, "a")
        c.note(k, 1, "a", 0, None)
        c.note(k, 2, "b", 1, "wrong")
        c.note(k, 3, None, None, None)
        self.assertEqual(c.summary(k)["best"]["identity"], "a")
        c.note(k, 4, "c", 2, None)
        self.assertEqual(c.summary(k)["best"]["identity"], "c")
        self.assertIsNone(c.summary((2, 4, "a"))["best"])


class Monitor(ut.TestCase):
    def test_progress(self):
        from harness import Monitor
        from trail import Pose

        m = Monitor()

        def sample(i, x, yaw=0, g=0):
            return m.observe(g, i * 0.4, Pose(x, 0, yaw), 0.4, (1, 0), None)["state"]

        self.assertEqual(sample(0, 0), "uncertain")
        self.assertEqual(sample(1, 0.2), "on_track")
        self.assertEqual(sample(2, 0.45), "on_track")
        sample(3, 0.73)
        sample(4, 1)
        sample(5, 1.19)
        self.assertEqual(sample(6, 1.37), "overshot")
        self.assertEqual(sample(7, 1.4, g=1), "uncertain")
        for i in range(8, 16):
            result = sample(i, 1.4, g=1)
        self.assertEqual(result, "stalled")
        self.assertNotEqual(sample(16, 1.4, 1, g=1), "stalled")

    def test_short_occlusion(self):
        from harness import Monitor
        from trail import Pose

        m = Monitor()
        for i in range(3):
            m.observe(1, i * 0.4, Pose(0.1 * i, 0, 0), 0.4, None, [940, 850])
        self.assertNotEqual(
            m.observe(1, 1.2, Pose(0.3, 0, 0), 0.4, None, None)["state"], "overshot"
        )
        self.assertIsNone(m.observe(1, 1.1, Pose(0.4, 0, 0), 0.4, None, None))


class Contract(ut.TestCase):
    def test_ownership(self):
        from harness import Handoff

        h = Handoff()
        a = h.bind("one", 1, 0, 1, "go", "白门旁的花", "door", None)
        self.assertEqual(h.bind("one", 1, 0, 1, "go", "白门旁的花", "door", None), a)
        self.assertEqual(
            h.end(a, True, False, {"best": None}, "on_track", 1.0, [])["status"],
            "needs_observation",
        )
        b = h.bind("one", 1, 0, 2, "go", "白门旁的花", "door", None)
        self.assertNotEqual(a, b)
        self.assertIsNone(h.end(a, True, True, {}, "on_track", 1.0, []))
        self.assertIsNone(h.report)
        h.cancel()
        self.assertIsNone(h.end(b, True, False, {}, "on_track", 1.0, []))


class Prefetch(ut.TestCase):
    def test_superseded_and_stale(self):
        from harness import Latest
        from trail import Pose

        w = Latest()
        pose = Pose(0, 0, 0)
        a = w.reserve("key", 0, pose)
        b = w.reserve("key", 1, pose)
        w.publish(b, {"xy": [4, 4]})
        w.publish(a, {"xy": [1, 1]})
        self.assertIsNone(w.get("other_version", 2, pose))
        self.assertIsNone(w.get("key", 2, Pose(1, 0, 0)))
        self.assertIsNone(w.get("key", 2, Pose(0, 0, 0.5)))
        self.assertIsNone(w.get("key", 80, pose))
        self.assertEqual(w.get("key", 2, pose)["xy"], [4, 4])
        w.close()
        w.publish(b, {"xy": [1, 1]})
        self.assertIsNone(w.get("key", 2, pose))

    def test_repeat_requires_same_exposure(self):
        from harness import ObservationCache

        m = ObservationCache()
        calls = []

        def ask():
            calls.append(1)
            return {"action": "navigate"}

        for t, ctx in [(1, {}), (1, {}), (2, {}), (2, {"lock": 1})]:
            m.observe((0,), t, ctx, [b"img"], ask)
        self.assertEqual(len(calls), 3)


class Recovery(ut.TestCase):
    def test_novel_and_repeat(self):
        from harness import RecoveryHistory
        from trail import Pose

        h = RecoveryHistory()
        p = Pose(0, 0, 0)
        q = Pose(0, 0, 0.61)
        choices = ["scan_left", "scan_right"]
        h.seen(0, p)
        h.begin(0, p, "scan_left", 1, False)
        self.assertIsNone(h.after(0, q, 1, False))
        self.assertEqual(h.after(0, q, 2, False)["effect"], "new_view")
        h.begin(0, p, "scan_left", 3, False)
        self.assertEqual(h.after(0, q, 4, False)["effect"], "unchanged")
        self.assertEqual(h.rank(0, p, 0, choices)[0], "scan_right")
        self.assertEqual(h.rank(0, p, 0, choices[:1]), choices[:1])
        self.assertEqual(h.rank(1, p, 0, choices), choices)
        h.begin(1, p, "scan_left", 5, False)
        self.assertIsNone(h.after(2, q, 6, True))


class Dense(ut.TestCase):
    def test_alignment(self):
        from dense_nav import align
        from trail import Pose

        rows = [(i, i, 0, 0, [i + 2, 3, 0, 40]) for i in range(3)]
        p = Pose(2, 0, 0)
        self.assertIsNone(align(rows[1:], p)[0])
        self.assertIsNone(align(rows, Pose(6, 0, 0))[0])
        self.assertAlmostEqual(align(rows, p)[0].x, 2.0)
        self.assertIsNone(align(rows + [(3, 2, 0, 0, [15, 2, 0, 50])], p)[0])
        self.assertIsNone(align(rows[:1] * 4, p)[0])

    def test_floor(self):
        from dense_nav import Survey
        from route_grid import Costmap
        from atlas import Transform
        import numpy as np

        points = np.array(
            [
                [x * 0.1, y * 0.1, -0.52]
                for x in range(-20, 61)
                for y in range(-25, 26)
                if (x - 15) ** 2 + (y + 12) ** 2 > 4
            ]
            * 5
            + [[2, 0, 0.1]] * 10
        )
        layer = Survey(points, "abc")
        g = Costmap([(0, -1), (4, 1)])
        self.assertEqual(layer.attach(g, Transform(), "bad")["reason"], "version")
        self.assertFalse(g.free().any())
        g.exclude((3, -1))
        self.assertEqual(layer.attach(g, Transform(), "abc")["reason"], "loaded")
        self.assertFalse(g.free()[g.cell((1.5, -1.2))[::-1]])
        self.assertFalse(g.free()[g.cell((3, -1))[::-1]])
        self.assertFalse(g.free()[g.cell((2.3, 0))[::-1]])
        path = g.plan((0, 0), (4, 0))
        self.assertTrue(path)
        self.assertTrue(g.survey_cells(path))
        self.assertFalse(g.visible((0, 0), (4, 0), g.free(), None))
        g.detach_survey()
        self.assertFalse(g.free().any())


class Learning(ut.TestCase):
    def test_revoke_and_review(self):
        import experience
        from planner import Places
        from trail import Pose
        from atlas import Transform

        a = Places(":memory:")
        self.addCleanup(a.close)
        p = Pose(1, 0, 0)
        for i in range(3):
            run = str(i)
            events = [
                dict(kind="start"),
                dict(kind="request", speed=[0.2, 0, 0]),
                dict(
                    kind="recovery_evidence",
                    step=1,
                    goal="红椅",
                    origin=vars(p),
                    strategy="scan_right",
                    effect="reacquired",
                    stamp=10,
                ),
                dict(kind="verified", step=1, task_kind="go", goal="红椅", node=1),
                dict(kind="finish"),
            ]
            a.append_events("s", run, events)
            label = dict(
                run=run,
                outcome="success",
                interventions=0,
                collision=False,
                corrections=[],
            )
            a.assess("s", label)

        def score(site="s", pose=p):
            return experience.scores(
                a.db,
                site,
                "live",
                "红椅",
                pose,
                {str(i): Transform() for i in range(3)},
            )[0]

        self.assertGreater(score()["scan_right"], 0)
        self.assertFalse(score("t"))
        self.assertFalse(score(pose=Pose(1, 0, 2)))
        a.assess("s", dict(label, collision=True))
        a.assess("s", dict(label, run="0", exclude_learning=True))
        self.assertFalse(score())
        a.assess("s", label)
        self.assertTrue(score())
        a.assess("s", dict(label, interventions=1))
        self.assertFalse(score())
        self.assertFalse(experience.eligible(dict(label, outcome="failed"), events))
        self.assertFalse(experience.eligible(label, events + [dict(kind="teleop")]))
        a.clear("s")
        self.assertFalse(score())


class Console(ut.TestCase):
    def test_snapshot_and_report(self):
        from live import Live
        import harness

        c = Live(":memory:")
        self.addCleanup(c.close)
        self.assertEqual(c.snapshot("a")["harness"]["version"], "4.0")
        self.assertFalse(c.active or c.authorized or c.motor)
        summary = harness.summary(
            [
                dict(kind="dense_layer", reason="loaded"),
                dict(kind="dense_path", new_cells=5),
                dict(kind="recovery_evidence", effect="new_view"),
                dict(kind="dense_traversal", new_cells=1),
            ]
        )
        self.assertEqual(
            (summary["paths"], summary["crossings"], summary["reacquired"]), (1, 1, 0)
        )


class Integration(ut.TestCase):
    def test_two_future_objects_do_not_collapse(self):
        from navigation import Executive
        from trail import Pose

        ex = Executive()
        p = Pose(0, 0, 0)
        ex.note(1, 140, p, b"a", 0)
        ex.note(1, 870, p, b"b", 0)
        ex.enter(1, dict(kind="go", goal="门旁的椅子"))
        self.assertIsNone(ex.recall(p, 0))
        self.assertIsNone(ex.look_direction(p, 0))
        ex.note(1, 145, p, b"c", 0)
        self.assertEqual(ex.recall(p, 0)[1], b"c")

    def test_background_revision(self):
        import harness
        from trail import Pose
        from planner import Places
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.db"
            db = Places(path)
            try:
                site, run = "s", "r"
                pose = Pose(0, 0, 0)
                db.spatial.note(site, run, 1, "椅子", 1, pose, 450)
                k = site, run, 1, 1, 0, "椅子", harness.revision(db.db, site), ()
                self.assertEqual(
                    harness.prepare(path, k, pose)["hint"]["observations"], 1
                )
                db.spatial.note(site, run, 1, "椅子", 2, pose, 500)
                self.assertIsNone(harness.prepare(path, k, pose))
            finally:
                db.close()

    def test_dense_route_is_consumed_by_live(self):
        from live import Live, Run
        from trail import Pose, Mark, Guide
        from planner import Journey
        from site_scan import SiteScan, SITE
        from dense_nav import Survey
        import numpy as np
        import json

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.site = SITE
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        r.j = Journey([dict(kind="return", goal="回到起点")], 1)
        r.text = "回到起点"
        r.here = 2
        r.trail.bind(c.feedback.track.generation)
        scan = SiteScan.__new__(SiteScan)
        scan.rev = "survey"
        scan.first = 1
        scan.latest = {}
        scan.layer = Survey(
            np.array(
                [
                    [i * 0.1, j * 0.1, -0.52]
                    for i in range(-9, 40)
                    for j in range(-10, 34)
                ]
                * 4
            ),
            scan.rev,
        )
        scan.c = c
        c.scan = scan
        self.addCleanup(setattr, c, "scan", None)
        db = c.db.db
        db.execute("create table scan_observations(rev text,frame integer,fix text)")
        points = []
        for x, y in [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0)]:
            node = 1 if (x, y) == (0, 0) else 2 if (x, y) == (3, 0) else None
            key = c.db.add_frame(SITE, r.trail.id, Pose(x, y, 0), "sample", node, b"")
            db.execute(
                "insert into scan_observations values(?,?,?)",
                (scan.rev, key, json.dumps([x, y, 0, 42])),
            )
            points.append(Mark(key, Pose(x, y, 0), node))
        r.trail.points = points
        guide = Guide(list(reversed(points)))
        picked = r.grid_candidate(guide, points[-1].pose, r.trail.generation, 1)
        self.assertIsNotNone(picked)
        self.assertIsNone(r.home_candidate(guide, points[-1].pose, picked, None))
        r.adopt_grid(picked, 7)
        self.assertTrue(
            any(e["kind"] == "dense_path" and e["new_cells"] > 0 for e in r.pending)
        )
        scan.rev = "other"
        self.assertFalse(scan.consistent(r.grid, r.trail.id, points[-1].pose))
        r.project_survey(points[-1].pose)
        self.assertFalse(r.grid.survey)

    def test_proof_is_separate_from_completion(self):
        from audit_v4 import compare_evidence

        rows = [dict(kind="step", goal="白门左侧的红色箱子", step=1)]
        for target in ("木柱旁的箱子", "白门右侧的箱子", "白门左侧的箱子"):
            rows.append(
                dict(
                    kind="cloud",
                    tool="observe",
                    step=1,
                    answer=dict(
                        action="arrived", target_visible=True, target_identity=target
                    ),
                )
            )
        self.assertEqual(
            compare_evidence(rows),
            {"checked": 3, "conflicts": 2, "arrival_conflicts": 2},
        )

    def test_current_target_consistency(self):
        from harness import Candidates
        from trail import Pose

        c = Candidates()
        key = 1, 0, "go"
        c.note(key, 1, "door", 0.52, None, Pose(0, 0, 0))
        self.assertIsNotNone(c.direction(key, Pose(0, 0, 0)))
        self.assertIsNone(c.direction(key, Pose(5, 0, 0)))
        c.note(key, 2, "door", 0.52, "wrong", Pose(0, 0, 0))
        self.assertIsNone(c.direction(key, Pose(0, 0, 0)))

    def test_cloud_idle_time_not_sum(self):
        from audit_v4 import timing

        e = [
            dict(kind="cloud_start", t=0, call_id="a"),
            dict(kind="cloud_start", t=0.25, call_id="b"),
            dict(kind="cloud", t=1, call_id="a", ms=1000),
            dict(kind="cloud_cancel", t=1.4, call_id="b"),
            dict(kind="cloud_start", t=2, call_id="c"),
            dict(kind="request", t=2.4, speed=[0.1, 0, 0]),
            dict(kind="cloud", t=3, call_id="c", ms=1000),
        ]
        self.assertEqual(timing(e)["cloud_no_request_ms"], 1400)

    def test_reversed_description(self):
        from navigation import reference_conflict

        def check(name):
            return reference_conflict(
                "门左侧的椅子",
                dict(
                    target_identity=name,
                    action="arrived",
                    target_visible=True,
                    semantic=True,
                ),
            )

        self.assertIsNone(check("椅子右侧紧邻门"))
        self.assertTrue(check("椅子左侧紧邻门"))


class ComparePlanner(ut.TestCase):
    def test_comparison_exposes_blocked_shortcuts(self):
        from replay_dense import evaluate
        from dense_nav import Survey
        import numpy as np

        points = np.array(
            [[i * 0.1, j * 0.1, -0.52] for i in range(-9, 41) for j in range(-10, 30)]
            * 4
        )
        survey = Survey(points, "rev")
        rows = [
            (i, x, y, 0, [x, y, 0, 38])
            for i, (x, y) in enumerate(
                [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0)]
            )
        ]
        result = evaluate(survey, rows)
        self.assertGreater(result["paired_plans"], 0)
        self.assertEqual(
            result["paired_plans"],
            result["shorter"] + result["longer"] + result["similar"],
        )


class Arbitration(ut.TestCase):
    def test_candidate_ranking(self):
        from route_grid import shortcut_decision

        self.assertEqual(shortcut_decision(4, 5, True, True), "no_gain")
        self.assertEqual(shortcut_decision(4, None, True, False), "endpoint_conflict")
        self.assertEqual(shortcut_decision(4, None, True, True), "disconnected")
        self.assertEqual(shortcut_decision(4, 2, True, True), "shorter")
        self.assertEqual(shortcut_decision(None, 2, True, True), "connection")
        self.assertEqual(shortcut_decision(4, 2, False, True), "origin_conflict")
