import unittest
import math
from trail import Pose


class CrossTrip(unittest.TestCase):
    def test_older_observations_are_searchable(self):
        from planner import Places

        p = Places(":memory:")
        self.addCleanup(p.close)
        for trip, n in [("long", 82), ("query", 4)]:
            for i in range(n):
                p.add_frame(
                    "S",
                    trip,
                    Pose(i, 0, 0),
                    "place" if i == 16 else "sample",
                    21 if i == 16 else None,
                    b"img",
                )
        recent, index = p.spatial.sequences(p.db, "S", "query")
        xs = [r[1] for r in index["long"]]
        self.assertIn(0, xs)
        self.assertIn(16, xs)
        self.assertIn(81, xs)
        self.assertEqual(xs, sorted(set(xs)))
        self.assertLessEqual(len(xs), 32)

    def test_rigid_alignment_uses_all_consistent_baselines(self):
        from atlas import fit

        # Symmetric noise along x, no true rotation. Centroid shift 1.02, 2.
        pairs = [((i, 0), (i + 1 + e, 2)) for i, e in enumerate([0.05, 0, 0, 0, 0.05])]
        t = fit(pairs)
        self.assertAlmostEqual(t.x, 1.02)
        self.assertAlmostEqual(t.y, 2)
        self.assertAlmostEqual(t.yaw, 0)
        self.assertIsNone(fit([((1, 0), (2, 2)), ((1.2, 0), (2.2, 2))]))

    def test_old_pair_replay_cannot_make_a_false_hypothesis_win(self):
        from atlas import Transform
        from location_belief import Belief

        h = Belief()
        a, b = Transform(), Transform(5, 0, 0)
        h.update(1, 1, {"A": (a, [(1, 2), (3, 4), (5, 6)])})
        h.update(1, 2, {"A": (b, [(7, 8), (9, 10), (11, 12)])})
        for k in range(3, 8):
            self.assertFalse(h.update(1, k, {"A": (b, [(7, 8), (9, 10), (11, 12)])}))
        self.assertFalse(h.update(1, 8, {"A": (b, [(7, 8), (9, 10)])}))
        self.assertFalse(h.update(1, 9, {"A": (b, [(7, 8), (9, 10), (11, 12)])}))


class TileTest(unittest.TestCase):
    def test_detector_understands_subject_without_claiming_relation(self):
        from vocabulary import query_label, category

        self.assertEqual(query_label("走到立柱旁的绿植跟前"), "potted plant")
        self.assertEqual(
            query_label("白色大门左侧的红色灭火器附近"), "red fire extinguisher"
        )
        self.assertIsNone(category("白色大门左侧的红色灭火器附近"))
        self.assertIsNone(query_label("去第二把椅子"))
        self.assertIsNone(query_label("去椅子和桌子"))
        self.assertEqual(query_label("去会议室门旁的背包"), "backpack")

    def test_crop_coordinates_and_cut_objects(self):
        from vocabulary import project_tile

        d = dict(label="bottle", box=[300, 300, 400, 600], score=0.6)
        b = project_tile(d, (100, 300, 500, 700))
        self.assertEqual(b["box"], [220, 420, 260, 540])
        self.assertEqual(d["box"], [300, 300, 400, 600])
        self.assertIsNone(
            project_tile(dict(d, box=[0, 120, 170, 450]), (100, 300, 500, 700))
        )
        self.assertIsNone(
            project_tile(dict(d, box=[300, 250, 420, 996]), (100, 300, 500, 700))
        )

    def test_ambiguous_full_view_cannot_be_resolved_by_a_crop(self):
        from vocabulary import detect_subjects
        import adapters

        class Model:
            def detect(self, jpeg, labels):
                a = dict(label="chair", box=[100, 110, 200, 410], score=0.6)
                return [a, dict(a, box=[550, 110, 650, 410])]

        ctx = dict(current=dict(goal="椅子"), detail_x=150)
        self.assertEqual(detect_subjects(Model(), adapters.sample(), ctx), {})


class SubtypeCheck(unittest.TestCase):
    def test_secondary_detection_with_ambiguous_target_never_confirms_place(self):
        from vocabulary import detect_subjects
        import numpy as np, cv2

        class Model:
            def detect(self, jpeg, labels):
                width = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0).shape[1]
                if width > 600:
                    return []
                return [dict(label="red chair", box=[300, 310, 410, 730], score=0.55)]

        ctx = dict(current=dict(goal="椅子"), route=dict(turn_deg=-11))
        jpeg = cv2.imencode(".jpg", np.zeros((540, 960), np.uint8))[1].tobytes()
        row = detect_subjects(Model(), jpeg, ctx)[-1]
        self.assertTrue(row["tiled"])
        self.assertEqual(row["label"], "chair")
        self.assertLess(abs(row["x"] - 574), 2)
        self.assertNotIn("action", row)


class HomeAndRevisit(unittest.TestCase):
    def test_reverse_home_requires_two_current_map_matches(self):
        from relocalize import home_support

        start = Pose(0, 0, 0)
        now = Pose(0.32, 0, math.pi)
        origin = dict(x=5, y=4, yaw=math.pi / 2, inliers=65)
        here = dict(x=5, y=4.4, yaw=-math.pi / 2, inliers=25)
        pairs = [(origin, here), (origin, here)]
        self.assertEqual(home_support(start, now, pairs), 2)
        self.assertEqual(home_support(start, now, pairs[:1]), 0)
        self.assertFalse(
            home_support(start, now, [pairs[0], (origin, dict(here, inliers=9))])
        )
        for change in [dict(x=6), dict(yaw=0), dict(y=3.6)]:
            self.assertFalse(
                home_support(start, now, [*pairs, (origin, dict(here, **change))])
            )
        self.assertFalse(home_support(start, Pose(1, 0, math.pi), pairs))

    def test_revisit_needs_destination_geometry_detection_and_location(self):
        from boundary import bound_revisit

        ctx = dict(
            current=dict(kind="revisit", goal="之前走到的椅子"),
            destination=4,
            route=dict(
                near=False,
                turn_deg=-4,
                goal_distance_m=1.9,
                frames_left=0,
                next_place=4,
                can_align=False,
            ),
        )
        hit = dict(label="chair", score=0.47, box=[530, 350, 610, 550], x=570)
        obs = bound_revisit(ctx, hit, "chair by the door", True)
        self.assertEqual(obs["match"], 4)
        self.assertIn("chair by the door", obs["instruction"])
        self.assertEqual(obs["action"], "navigate")
        for change in [
            dict(label="bench"),
            dict(score=0.21),
            dict(x=140),
            dict(box=[500, 250, 640, 850]),
        ]:
            self.assertIsNone(
                bound_revisit(ctx, dict(hit, **change), "chair by the door", True)
            )
        self.assertIsNone(bound_revisit(ctx, hit, "chair by the door", False))
        self.assertIsNone(
            bound_revisit(dict(ctx, destination=5), hit, "chair by the door", True)
        )
        self.assertIsNone(
            bound_revisit(dict(ctx, stops=1), hit, "chair by the door", True)
        )
        self.assertIsNone(bound_revisit(ctx, hit, "table by the door", True))


class Continuity(unittest.TestCase):
    def test_revisit_can_use_shorter_autonomous_return_in_same_trail(self):
        from trail import Guide, Mark
        from route_grid import measured_loop, build_grid

        points = [
            (0, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (3, 0),
            (2, 0),
            (1, 0),
            (0, 0),
        ]
        marks = [
            Mark(i, Pose(x, y, 0), {0: 11, 5: 12, 8: 11}.get(i))
            for i, (x, y) in enumerate(points)
        ]
        g = Guide(marks[:6], forward=True)
        loop = measured_loop(g, marks)
        self.assertEqual(loop, points[5:])
        grid = build_grid(None, None, "run", g.path, (), loop=loop)
        route = grid.plan((0, 0), (3, 0))
        self.assertAlmostEqual(
            sum(math.dist(a, b) for a, b in zip(route, route[1:])), 3
        )
        self.assertFalse(measured_loop(g, marks[:-1]))
        self.assertFalse(measured_loop(g, marks[:6] + marks[7:]))
        self.assertFalse(
            measured_loop(g, marks[:6] + [Mark(6, marks[6].pose, 13)] + marks[7:])
        )
        self.assertFalse(measured_loop(g, marks[:-1] + [Mark(8, Pose(0, 0.6, 0), 11)]))
        self.assertFalse(measured_loop(Guide(marks[:6]), marks))

    def test_only_progress_after_stop_can_restore_local_continuation(self):
        from trail import Guide, Mark
        from live import Live, Run
        from types import SimpleNamespace
        from unittest.mock import patch

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.authorized = c.driving = True
        c.feedback.track.rows.append(dict(x=0.61, y=0, yaw=0))
        for x, stop, expected in [
            (0, True, 1),
            (0.55, False, 1),
            (1.15, False, 1),
            (0, False, 0),
        ]:
            r = c.worker = Run(c)
            r.j = SimpleNamespace(current={"kind": "return"})
            r.sent = True
            r.stops = 1
            r.route_miss = (1, Pose(x, 0, 0))
            r.watch_guide = r.trail.active = Guide(
                [Mark(i, Pose(i, 0, 0), None) for i in range(4)]
            )
            with patch.object(r, "brake"), patch.object(r, "mark"):
                self.assertEqual(r.check_route(model_stop=stop), bool(expected))
                self.assertEqual(r.stops, expected)
                self.assertEqual(r.route_miss is None, not expected)


class LocalChecks(unittest.TestCase):
    def example(self, **kwargs):
        from test_boundary_dispatch import BoundaryDispatch

        f = BoundaryDispatch()
        self.addCleanup(f.doCleanups)
        return f.route(**kwargs)

    def test_status_polling_never_reads_training_tables_in_mission(self):
        run, _ = self.example()
        queries = []
        run.c.db.db.set_trace_callback(queries.append)
        run.c.feedback.track.rows.clear()
        run.c.snapshot("monitor")
        self.assertFalse(any("demo" in q.lower() for q in queries))

    def test_two_localized_maps_do_not_skip_second_observation(self):
        from unittest.mock import patch

        run, a = self.example(x=4.7, yaw=math.pi)
        guide = run.trail.select(run.j)
        guide.cursor = guide.target = len(guide.path) - 1
        run.sfm_cache["map", run.trail.points[0].id] = dict(inliers=16)
        with (
            patch.object(run, "register_route"),
            patch.object(
                run.c.db.spatial, "models", return_value=[("a", b"A"), ("b", b"B")]
            ),
            patch.object(run.c.feedback.track, "view", return_value={"still": True}),
            patch("relocalize.verify_home", return_value=2),
            patch.object(run, "ask", side_effect=AssertionError("cloud")),
        ):
            obs, stamp, pic = run.observe(a)
            self.assertTrue(obs["local"])
            self.assertEqual(obs["action"], "arrived")
            self.assertIsNone(run.observation_issue(obs, a, stamp, pic))
            self.assertFalse(run.j.confirm(a, stamp))
            self.assertFalse(run.j.confirm(a, stamp))
            self.assertFalse(run.j.done)

    def test_final_revisit_cannot_finish_via_detection(self):
        from unittest.mock import patch
        from trail import Guide, Mark

        r, a = self.example(x=3.1)
        r.j.steps[1] = dict(kind="revisit", goal="之前走到的椅子")
        r.j.descriptions[a] = "chair by the door"
        r.j.saved[r.j.current["goal"]] = a
        r.trail.guide_index = 1
        r.trail.active = Guide(
            [Mark(4, Pose(3, 0, 0), None), r.trail.points[0]], forward=True
        )
        r.trail.active.refine_goal = False
        r.c.use_world = True
        f = dict(
            status="方向一致",
            visibility=0.96,
            similarity=0.75,
            frame=r.trail.points[0].id,
            place=a,
        )
        hits = {-1: dict(label="chair", score=0.5, box=[450, 300, 550, 510], x=500)}
        with (
            patch.object(r.c.feedback.track, "view", return_value={"still": True}),
            patch.object(r.route_vision, "observe", return_value=f),
            patch("vocabulary.observe", return_value=hits),
            patch.object(r, "ask", side_effect=AssertionError("cloud")),
        ):
            obs, stamp, pic = r.observe(a)
            self.assertTrue(obs["local"])
            self.assertEqual(obs["action"], "navigate")
            self.assertIsNone(r.observation_issue(obs, a, stamp, pic))
            self.assertNotEqual(r.here, a)
            self.assertFalse(r.j.done)


class GridContinuity(unittest.TestCase):
    def test_short_virtual_samples_can_roll_only_on_known_chord(self):
        from route_grid import Costmap, GridGuide
        from trail import Mark
        from unittest.mock import patch

        points = [(0, 0), (1, 0), (1.25, 0), (2, 0), (3, 0)]
        grid = Costmap(points)
        grid.add_track(points)
        a, b = Mark(1, Pose(0, 0, 0), 111), Mark(2, Pose(3, 0, 0), 222)
        with patch.object(grid, "plan", return_value=points):
            for obstacle in (False, True):
                g = GridGuide.make(grid, a, b)
                if obstacle:
                    x, y = grid.cell((1.55, 0))
                    grid.obstacles[y, x] = 1
                p = Pose(0.92, 0, 0)
                self.assertTrue(g.reached(p))
                self.assertEqual(g.continue_edge(p, 1), not obstacle)
                self.assertEqual(g.target, 1 if obstacle else 3)
                self.assertEqual(g.cursor, g.target)

    def test_colour_conflict_never_supplies_revisit_instruction(self):
        from boundary import bound_revisit
        from vocabulary import subject_boxes

        ctx = dict(
            current=dict(kind="revisit", goal="之前走到的椅子"),
            destination=4,
            route=dict(
                near=False,
                turn_deg=-4,
                goal_distance_m=1.9,
                frames_left=0,
                next_place=4,
                can_align=False,
            ),
        )
        hit = dict(label="black chair", score=0.47, box=[530, 350, 610, 550], x=570)
        hit = subject_boxes([hit], "chair")[0]
        self.assertIsNone(bound_revisit(ctx, hit, "red chair by the door", True))
