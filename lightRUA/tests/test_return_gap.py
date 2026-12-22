"""A missed station created a long loop and a disconnected earlier sample."""

import math
import unittest
from unittest.mock import patch

from route_grid import GridGuide, build_grid
from evaluate_demo import align_demo
from spatial import path_length
from trail import Mark, Pose


def route(points):
    return [Mark(i, Pose(x, y, 0), None) for i, (x, y) in enumerate(points)]


class Gap(unittest.TestCase):
    def test_a_gap_is_not_an_edge_and_does_not_delete_other_paths(self):
        path = route([(0, 0), (1, 0), (3, 0), (4, 0)])
        grid = build_grid(None, None, "trial", path, ())
        self.assertIsNotNone(grid)
        self.assertIsNone(GridGuide.make(grid, path[0], path[-1]))
        self.assertFalse(grid.permits(Pose(2, 0, 0)))
        grid.add_track([(1, 0), (1, 1), (2, 1), (3, 1), (3, 0)])
        plan = GridGuide.make(grid, path[0], path[-1])
        self.assertIsNotNone(plan)
        self.assertGreater(path_length(plan.path), 5.5)

    def test_gap_on_discarded_loop_without_any_prior_demo(self):
        path = route([(0, 0), (1, 0), (1, 1), (4, 1), (1, 0), (2, 0), (3, 0)])
        grid = build_grid(None, None, "trial", path, ())
        self.assertIsNotNone(grid)
        self.assertAlmostEqual(
            path_length(GridGuide.make(grid, path[0], path[-1]).path), 3
        )

    def test_live_choice_compares_shortcut_even_with_an_earlier_gap(self):
        import adapters
        from live import Live, Run
        from planner import Journey

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        pic = adapters.sample()
        start, end = [c.db.save(c.site, name, pic) for name in ("入口", "展位")]
        r.j = Journey(
            [{"kind": "go", "goal": "展位"}, {"kind": "return", "goal": "回到起点"}],
            start,
        )
        r.j.index = 1
        r.here = end
        r.executive.enter(1, r.j.current)
        r.trail.bind(c.feedback.track.generation)
        r.text = "前往展位，回到起点"
        pts = [(0, 0), (1, 0), (1, 1), (4, 1), (1, 0), (2, 0), (3, 0)]
        for i, (x, y) in enumerate(pts):
            r.trail.capture(
                c.db,
                c.site,
                Pose(x, y, 0),
                pic,
                "start" if not i else "place",
                start if not i else end if i == 6 else None,
            )
        c.feedback.track.rows.append({"t": 1, "x": 3, "y": 0, "yaw": math.pi})
        with (
            patch.object(r, "frame", return_value=(1, pic)),
            patch.object(r, "ask", side_effect=AssertionError("cloud")),
        ):
            r.observe(start)
        self.assertIsInstance(r.trail.active, GridGuide)
        self.assertAlmostEqual(path_length(r.trail.active.path), 3)
        self.assertEqual(r.trail.active.path[-1].node, start)
        self.assertIsNone(c.motor)


class Departure(unittest.TestCase):
    def setUp(self):
        self.marks = route([(-0.39, 0.81), (3.23, -0.75), (7.18, -5.13), (-0.39, 0.81)])
        self.marks = [
            Mark(i, Pose(m.pose.x, m.pose.y, -0.38), i)
            for i, m in enumerate(self.marks)
        ]
        self.poses = [
            {"x": x, "y": y, "yaw": a}
            for x, y, a in [
                (1.32, 0.39, 1.24),
                (3.23, 3.61, 0.82),
                (7.54, 6.85, 1.11),
                (7.57, 6.88, 1.53),
                (7.59, 6.96, 2.6),
                (7.57, 6.99, -3.12),
                (7.54, 7, -2.7),
                (7.35, 6.83, -2.3),
                (7.07, 6.52, -2.31),
                (1.64, 0.36, 1.31),
            ]
        ]
        self.ids = [0, 1, 2, 9]

    def test_rejoin_at_measured_pivot_without_scaling_or_warping(self):
        hit = align_demo(self.poses, self.ids, self.marks)
        self.assertIsNotNone(hit)
        track, error = hit
        self.assertLessEqual(error, 0.4)
        self.assertLessEqual(math.dist(track[0], (7.18, -5.13)), 0.4)
        self.assertLessEqual(math.dist(track[-1], (-0.39, 0.81)), 0.4)
        self.assertAlmostEqual(
            math.dist(*track[-2:]), math.dist((7.07, 6.52), (1.64, 0.36))
        )

    def test_no_rejoin_by_fitting_random_later_crossing_or_bad_anchor(self):
        for p in self.poses[3:7]:
            p["yaw"] = 1.11
        self.assertIsNone(align_demo(self.poses, self.ids, self.marks))
        self.setUp()
        self.marks[1] = Mark(1, Pose(8, 8, 0), 2)
        self.assertIsNone(align_demo(self.poses, self.ids, self.marks))


class ViewChange(unittest.TestCase):
    def setUp(self):
        from live import Live, Run
        from planner import Journey

        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = self.r = c.worker = Run(c)
        r.j = Journey(
            [{"kind": "go", "goal": "桌子"}, {"kind": "go", "goal": "柜子"}], 1
        )
        r.j.index = 1
        r.trail.bind(0)
        r.visual_leg = True
        r.hint_pose = Pose(1.48, -0.03, -0.458)
        self.obs = {"target_visible": True, "target_consistent": True, "target_x": 633}
        self.hint = {"xy": [7.32, -5.33], "source": "aligned", "inliers": 4}
        self.start = Pose(3.23, -0.75, -1.23)

    def remember(self, hint):
        with patch.object(self.c.db.spatial, "hint", return_value=hint):
            self.r.map_hint(self.start, 0)

    def test_only_observer_after_turn_preserves_one_boundary_not_arrival(self):
        self.remember(self.hint)
        self.remember({"observer": [1.27, 0.14], "source": "local"})
        r = self.r
        r.prepare_approach(self.obs)
        self.assertIsNotNone(r.approach_watch)
        r.watch_visual = r.sent = True
        with patch.object(r, "brake") as brake:
            for i, (x, y, a) in enumerate(
                [
                    (4.61, -2.45, -0.44),
                    (5.46, -2.66, -0.26),
                    (6.54, -2.89, -0.16),
                    (7.44, -3.08, -0.25),
                ]
            ):
                self.c.feedback.track.rows.append({"t": i, "x": x, "y": y, "yaw": a})
                if r.check_route():
                    break
            brake.assert_called_once()
        self.assertTrue(r.approach_due)
        self.assertFalse(r.parked_goal())
        self.assertIsNone(r.j.confirmed)

    def test_near_estimate_alone_never_claims_corroborated_arrival(self):
        self.remember(self.hint)
        r = self.r
        r.prepare_approach(self.obs)
        r.watch_visual = r.sent = True
        self.c.feedback.track.rows.append({"t": 1, "x": 6.7, "y": -5, "yaw": -0.5})
        with patch.object(r, "brake"):
            self.assertTrue(r.check_route())
        self.assertFalse(r.parked_goal())
        self.assertIsNone(r.park_watch)

    def test_weak_opposite_conflicting_or_other_step_not_reused(self):
        r = self.r
        self.remember(dict(self.hint, inliers=2))
        r.prepare_approach(self.obs)
        self.assertIsNone(r.approach_watch)
        self.remember(self.hint)
        r.prepare_approach(dict(self.obs, target_x=80))
        self.assertIsNone(r.approach_watch)
        r.j.index = 0
        r.prepare_approach(self.obs)
        self.assertIsNone(r.approach_watch)
        r.j.index = 1
        self.remember(dict(self.hint, xy=[8, -1]))
        r.prepare_approach(self.obs)
        self.assertIsNone(r.approach_watch)

    def test_after_map_review_close_lateral_instance_cannot_run_past(self):
        r = self.r
        r.hint_pose = Pose(7.654, 2.318, 0.379)
        r.approach_checks.add(1)
        r.executive.landmark.identity = "柜子"
        obs = dict(
            self.obs,
            target_x=697,
            base_y=650,
            target_box=[678, 470, 716, 648],
            action="navigate",
        )
        self.remember(dict(xy=[8.34, 2.28], inliers=4))
        r.prepare_approach(obs)
        self.assertIsNotNone(r.approach_watch)
        r.watch_visual = r.sent = True
        with patch.object(r, "brake") as brake:
            for i in range(1, 13):
                self.c.feedback.track.rows.append(
                    dict(t=0.05 * i, x=7.654 + 0.025 * i, y=2.318, yaw=0.379)
                )
                if r.check_route():
                    break
            brake.assert_called_once()
        self.assertTrue(r.parked_goal())
        self.assertIsNone(r.j.confirmed)
        self.assertIsNone(r.park_watch)
        self.assertIsNone(r.j.destination())

    def test_close_watch_requires_fresh_target_and_same_context(self):
        r = self.r
        r.hint_pose = Pose(7.654, 2.318, 0.379)
        r.approach_checks.add(1)
        r.executive.landmark.identity = "柜子"
        obs = dict(
            self.obs,
            target_x=697,
            base_y=650,
            target_box=[678, 470, 716, 648],
            action="navigate",
        )
        self.remember(dict(xy=[8.34, 2.28], inliers=4))
        for change in [
            dict(target_consistent=False),
            dict(target_x=230),
            dict(base_y=430),
            dict(target_box=None),
            dict(instruction="Walk through the door"),
        ]:
            r.prepare_approach(dict(obs, **change))
            self.assertIsNone(r.approach_watch)
        r.goal_estimate.observe((1, 1, "柜子"), None)
        r.prepare_approach(obs)
        self.assertIsNone(r.approach_watch)

    def test_feedback_fault_report_preserves_diagnostic(self):
        c = self.c
        c.feedback.trip = 0
        c.feedback.track.fail("里程断流")
        with (
            patch("live.link_up", return_value=True),
            patch.object(c.camera, "latest", return_value=(1, b"")),
        ):
            c.tick()
        self.assertFalse(c.active)
        self.assertIn("里程断流", c.status)


class DispatchDetails(unittest.TestCase):
    def test_local_goal_describes_measured_direction_instead_of_invisible_waypoint(
        self,
    ):
        from planner import local_goal

        for angle, description in [(-5, "ahead"), (-24, "right"), (21, "left")]:
            obs = local_goal(
                {"proximity": "absent", "target_consistent": False, "match": 0},
                {
                    "current": {"kind": "return"},
                    "route": {
                        "near": False,
                        "can_align": False,
                        "turn_deg": angle,
                        "distance_m": 1.6,
                    },
                },
            )
            self.assertEqual(obs["action"], "navigate")
            self.assertIn(description, obs["instruction"])
            self.assertNotIn("waypoint", obs["instruction"])

    def test_replay_keeps_estimate_but_never_marks_it_as_confirmed(self):
        from planner import Places
        from replay_spatial import approach_boundaries

        store = Places(":memory:")
        self.addCleanup(store.db.close)

        def frame(k, x, y, yaw):
            return {
                "kind": "frame",
                "step": 0,
                "key": k,
                "pose": {"x": x, "y": y, "yaw": yaw},
            }

        store.append_events(
            "site",
            "run",
            [
                {
                    "kind": "step",
                    "step": 0,
                    "goal": "柜台",
                    "skill": "navigate_to_landmark",
                },
                {"kind": "spatial_hint", "step": 0, "xy": [7.32, -5.33], "inliers": 4},
                frame(1, 1.48, -0.03, -0.458),
                {"kind": "spatial_hint", "step": 0, "observer": [1, 0]},
                {
                    "kind": "cloud",
                    "step": 0,
                    "answer": {
                        "target_x": 633,
                        "target_visible": True,
                        "target_consistent": True,
                        "action": "navigate",
                    },
                },
                {"kind": "segment", "step": 0, "task": "vlnce"},
                frame(2, 6.54, -2.89, -0.16),
                frame(3, 7.44, -3.08, -0.25),
            ],
        )
        hits = list(approach_boundaries(store.db, "run"))
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["review_only"])
        self.assertEqual(hits[0]["frame"], 3)
