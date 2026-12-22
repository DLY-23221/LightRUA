import math
import unittest

import numpy as np

from course import LocalCourse
from trail import Guide, Mark, Pose


def marks(points):
    return [
        Mark(i, Pose(x, y, 0), 10 if i == 0 else 11 if i == len(points) - 1 else None)
        for i, (x, y) in enumerate(points)
    ]


class FieldRegression(unittest.TestCase):
    def test_first_tenth_opposes_sustained_curve_both_directions(self):
        # Rounded prediction from a94e6af0, first moving frame after warm-up.
        arc = [
            (0.148, 0.028, 0.141),
            (0.297, 0.04, 0.01),
            (0.446, 0.032, -0.122),
            (0.595, 0.005, -0.218),
            (0.742, -0.032, -0.266),
            (0.890, -0.074, -0.282),
            (1.037, -0.117, -0.286),
            (1.183, -0.161, -0.298),
            (1.329, -0.207, -0.320),
            (1.472, -0.256, -0.341),
        ]
        for sign in [1, -1]:
            co = LocalCourse()
            pred = dict(
                stop=False,
                speed=[0.4445, sign * 0.0841, sign * 0.4216],
                waypoints=[(x, y * sign, a * sign) for x, y, a in arc],
            )
            for i in range(4):
                v, side, w = co.command(pred, dict(x=0.035 * i, y=0, yaw=0))
                self.assertGreater(v, 0)
                self.assertLess(sign * w, 0)
                self.assertLessEqual(sign * side, 0)
            self.assertTrue(co.refresh)
            self.assertEqual(co.command(dict(pred, stop=True), None), [0, 0, 0])

    def test_dont_flatten_s_turn_or_sidestep(self):
        for path in [
            [
                (i * 0.14, 0.1 * math.sin(i * 0.48), 0.2 * math.cos(i * 0.48))
                for i in range(1, 11)
            ],
            [(0, 0.1 * i, 0) for i in range(1, 11)],
        ]:
            pred = dict(
                stop=False, speed=[path[0][i] * 3 for i in range(3)], waypoints=path
            )
            self.assertEqual(
                LocalCourse().command(pred, dict(x=0, y=0, yaw=0)), pred["speed"]
            )

    def test_forward_terminal_approach_and_missed_goal(self):
        g = Guide(marks([(0, 0), (1, 0), (2, 0)]))
        g.hint(Pose(0, 0, 0))
        self.assertFalse(g.reached(Pose(1.21, 0, 0)))
        self.assertFalse(g.hint(Pose(1.21, 0, 0))["near"])
        self.assertTrue(g.reached(Pose(1.65, 0, 0)))
        self.assertTrue(g.reached(Pose(2.55, 0, 0)))

    def test_route_has_no_cloud_translation_dependency(self):
        from planner import ROUTE_INSTRUCTION, goal_observation, local_goal

        c = dict(
            current=dict(kind="return"),
            route=dict(near=False, can_align=False, turn_deg=0),
        )
        desc, schema = goal_observation(c)
        self.assertNotIn("goal_en", schema["properties"])
        self.assertNotIn("goal_en", desc)
        args = dict(proximity="absent", target_consistent=False, match=0)
        for data in (args, dict(args, goal_en="turn left")):
            self.assertEqual(local_goal(data, c)["instruction"], ROUTE_INSTRUCTION)
        self.assertIn(
            "goal_en", goal_observation(dict(current=dict(kind="go")))[1]["required"]
        )

    def test_depth_support_and_occlusion(self):
        from environment import SurfaceView, fuse_component

        class Camera:
            def img_from_cam(self, points):
                return points[:, :2] / points[:, 2:] * 30 + 50

        def view(x, depth, point=True):
            return SurfaceView(
                np.array([[0.0, 0.0, 2.0]]) if point else np.empty((0, 3)),
                np.zeros((int(point), 3), "u1"),
                np.array([x, 0.0, 0.0]),
                np.eye(3),
                np.full((100, 100), depth),
            )

        def size(views):
            return len(fuse_component(Camera(), views)[0])

        self.assertEqual(size([view(0, 2), view(0.05, 2)]), 0)
        good = [view(0, 2), view(0.4, 2)]
        self.assertEqual(size(good), 1)
        self.assertEqual(size(good + [view(0.6, 1, False), view(0.9, 1, False)]), 1)
        self.assertEqual(size(good + [view(0.6, 4, False), view(0.9, 4, False)]), 0)
        self.assertEqual(size(good + [view(0.6, 4, False), view(0.61, 4, False)]), 1)
        self.assertEqual(
            size(good + [view(0.6, np.nan, False), view(0.9, np.nan, False)]), 1
        )

    def test_offset_goal_needs_alignment_not_another_forward_command(self):
        g = Guide(marks([(-0.44, -0.62), (-1.37, -0.41)]))
        p = Pose(-1.42, -1.206, 0.23)
        self.assertTrue(g.reached(p))
        self.assertFalse(g.hint(p)["near"])
        self.assertGreater(g.hint(p)["turn_deg"], 35)

    def test_shortcut_needs_real_anchor_pair_registered_clear_directed_and_continuous(
        self,
    ):
        import json
        from types import SimpleNamespace

        from planner import Places

        db = Places(":memory:")
        self.addCleanup(db.close)

        def store(trip, coords, ids):
            result = []
            for (x, y), node in zip(coords, ids):
                pose = Pose(x, y, 0)
                key = db.add_frame(
                    "A", trip, pose, "place" if node else "sample", node, None
                )
                result.append(Mark(key, pose, node))
            return result

        old = store("old", [(4, 2), (5, 2), (6, 2), (7, 2)], [61, None, None, 62])
        db.traversed("A", SimpleNamespace(id="old", points=old))
        p = store(
            "new",
            [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 0)],
            [11, None, None, None, None, 12],
        )

        def candidate(path=p, text="回起点"):
            return db.spatial.registered_return("A", "new", path, text)

        for m, k in [(p[0], 61), (p[-1], 62)]:
            db.db.execute("insert into map_aliases values (?,?,?)", ("A", m.id, k))
        self.assertIsNone(candidate())

        def label(collision):
            db.db.execute(
                "insert or replace into assessments values(?,?,?)",
                (
                    "A",
                    "old",
                    json.dumps(
                        dict(outcome="success", collision=collision, interventions=0)
                    ),
                ),
            )

        label(True)
        self.assertIsNone(candidate())
        label(False)
        result = candidate()
        self.assertEqual(
            [m.id for m in result], [p[0].id, old[1].id, old[2].id, p[-1].id]
        )
        self.assertAlmostEqual(result[1].pose.x, 1)
        self.assertIsNone(candidate(list(reversed(p))))
        self.assertIsNone(candidate(text="按原路返回"))
        db.block("A", 61, 62, "later")
        self.assertIsNone(candidate())

    def test_simplify_gentle_wiggles_but_not_corners(self):
        from spatial import smooth_corridor

        p = marks([(0, 0), (0.8, 0.09), (1.6, 0), (1.6, 0.8), (1.6, 1.6)])
        self.assertEqual(smooth_corridor(p, "回到起点"), [p[0], p[2], p[4]])
        self.assertEqual(smooth_corridor(p, "原路返回"), p)
        p[1] = Mark(1, p[1].pose, 3)
        self.assertIn(p[1], smooth_corridor(p, "回到起点"))
        parallel = marks([(0, 0), (0.8, 0), (1.6, 0), (0.8, 0.08), (0, 0.1)])
        self.assertIn(parallel[2], smooth_corridor(parallel, "返回"))

    def test_collision_is_not_clean_success(self):
        import dataset

        report = dict(
            run="r",
            site="A",
            outcome="success",
            interventions=0,
            collision=True,
            finished=True,
            odom_m=None,
            foreground_api_ms=0,
        )
        row = dataset.summarize([report])[0]
        self.assertEqual((row["success"], row["collisions"]), (0, 1))

    def test_final_alignment_budget_survives_repeated_stationary_checks(self):
        g = Guide(marks([(0, 0), (1, 0)]))
        p = Pose(0.5, 0, math.pi)
        g.hint(p)
        g.turns = 2
        g.hint(p)
        self.assertEqual(g.turns, 2)

    def test_collision_memory_retains_frames_but_is_not_a_shortcut(self):
        from types import SimpleNamespace

        from planner import Places

        db = Places(":memory:")
        self.addCleanup(db.close)
        import adapters

        a, b = [db.save("A", n, adapters.sample()) for n in ("a", "b")]
        path = []
        for i, node in enumerate([a, None, b]):
            p = Pose(i, 0, 0)
            path.append(Mark(db.add_frame("A", "r", p, "place", node, b""), p, node))
        db.traversed("A", SimpleNamespace(id="r", points=path))
        self.assertEqual(db.path("A", a, b), [b])
        db.append_events("A", "r", [dict(kind="start"), dict(kind="finish")])
        db.assess(
            "A",
            dict(
                run="r",
                outcome="success",
                collision=True,
                interventions=0,
                corrections=[],
            ),
        )
        self.assertFalse(db.path("A", a, b))
        self.assertFalse(db.path("A", b, a))
        self.assertFalse(db.spatial.return_path("A", a, b, "返回", 4))
        self.assertFalse(db.edge_sequence("A", a, b))
        self.assertFalse(db.spatial.snapshot("A", "r")["paths"])
        self.assertEqual(len(db.spatial.snapshot("A", "r")["track"]), 3)
        self.assertFalse(
            db.spatial.next_viewpoint("A", "r", Pose(0, 0, 0), (2, 0), ["r"])
        )

    def test_revisit_preserves_original_arrival_window(self):
        from types import SimpleNamespace

        from trail import Trail

        t = Trail()
        t.points = marks([(0, 0), (1, 0)])
        j = SimpleNamespace(
            index=1, current={"kind": "revisit"}, start=11, destination=lambda: 10
        )
        guide = t.select(j)
        self.assertTrue(guide.hint(Pose(0.72, 0, math.pi))["near"])

    def test_audit_counts_executed_impulses_without_route_tracking_or_warmup(self):
        from replay_spatial import arc_audit

        path = [
            [0.15 * i, y, h]
            for i, (y, h) in enumerate(
                [
                    (0.03, 0.14),
                    (0.04, 0.01),
                    (0.03, -0.12),
                    (0, -0.21),
                    (-0.03, -0.26),
                    (-0.074, -0.28),
                    (-0.12, -0.29),
                    (-0.16, -0.29),
                    (-0.21, -0.32),
                    (-0.26, -0.34),
                ],
                1,
            )
        ]
        pred = dict(
            kind="prediction",
            stamp=12,
            step=1,
            prediction=dict(waypoints=path, speed=[0.45, 0.09, 0.42], stop=False),
        )
        start = dict(kind="segment", task="vlnce")
        command = dict(kind="request", frame=12, speed=[0.45, 0.09, 0.42])
        rows = [
            start,
            dict(pred, stamp=11),
            pred,
            command,
            command,
            dict(start, guide={"frame": 2}),
            pred,
            command,
        ]
        result = arc_audit(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["opposed_requests"], 2)
        self.assertLess(result[0]["ref_yaw_rate"], 0)
