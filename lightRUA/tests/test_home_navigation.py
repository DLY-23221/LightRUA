"""HOME is a goal, not a sequence of required intermediate visits."""

import math
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Mark, Pose


class HomeNavigation(unittest.TestCase):
    def setUp(self):
        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.authorized = c.driving = True
        r = self.r = c.worker = Run(c)
        self.pic = pic = adapters.sample()
        a, b, d = self.ids = [
            c.db.save(c.site, t, pic) for t in ("入口", "展台", "书架")
        ]
        r.text = "去展台再去书架然后返回起点"
        r.j = Journey(
            [
                dict(kind="go", goal="展台"),
                dict(kind="go", goal="书架"),
                dict(kind="return", goal="返回起点"),
            ],
            a,
        )
        r.j.index = 2
        r.here = d
        r.executive.enter(2, r.j.current)
        r.trail.bind(c.feedback.track.generation)
        for i, (x, y) in enumerate(
            [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3)]
        ):
            node = {0: a, 3: b, 6: d}.get(i)
            r.trail.capture(
                c.db, c.site, Pose(x, y, 0), pic, "place" if node else "sample", node
            )
        self.pose(3, 3, -3 * math.pi / 4)
        r.frame = lambda: (1, pic)

    def pose(self, x, y, yaw):
        self.c.feedback.track.rows.clear()
        self.c.feedback.track.rows.append(dict(t=1, x=x, y=y, yaw=yaw))

    def observe(self):
        with patch.object(self.r, "ask", side_effect=AssertionError("cloud")):
            return self.r.observe(self.ids[0])[0]

    def test_independent_bearing_even_without_external_maps(self):
        r = self.r
        obs = self.observe()
        self.assertEqual(r.hint["direction"], "home")
        self.assertEqual(r.hint["turn_deg"], 0)
        self.assertEqual(r.observed_path, [self.ids[0]])
        self.assertEqual(obs["action"], "navigate")
        self.assertNotIn("recorded", obs["instruction"])
        r.watch_guide = r.trail.active
        r.sent = True
        self.pose(1.8, 2.2, -2.3)
        self.assertFalse(r.grid.permits(Pose(1.8, 2.2, -2.3)))
        self.assertFalse(r.check_route())
        self.assertFalse(r.grid_deviation)
        self.assertFalse(r.j.done)
        self.pose(0.2, 0.2, -2.3)
        with patch.object(r, "brake") as brake:
            self.assertTrue(r.check_route())
            brake.assert_called_once()
        self.assertFalse(r.j.done)
        self.assertIsNone(self.c.motor)

    def test_turn_toward_home_not_previous_station(self):
        self.pose(3, 3, 0)
        self.assertEqual(self.observe()["action"], "align")
        self.assertEqual(self.r.hint["turn_deg"], -135)

    def test_explicit_retrace_is_preserved(self):
        self.r.text = "去展台，再去书架，然后沿来路返回起点"
        self.observe()
        self.assertEqual(self.r.hint["direction"], "reverse")
        self.assertEqual(self.r.observed_path, self.ids[1::-1])

    def test_negated_retrace(self):
        self.r.text = "不必沿原路，直接返回起点"
        self.observe()
        self.assertEqual(self.r.hint["direction"], "home")

    def test_known_obstacle_on_bearing_is_not_overridden(self):
        import route_grid

        def build(*a, **kw):
            g = route_grid.build_grid(*a, **kw)
            x, y = g.cell((1.5, 1.5))
            g.obstacles[y, x] = 1
            return g

        with patch("live.build_grid", side_effect=build):
            self.observe()
        self.assertNotEqual(self.r.hint["direction"], "home")

    def test_recheck_from_new_pose_never_replays_old_bearing(self):
        self.observe()
        self.pose(2, 1, math.pi)
        self.r.sent = True
        self.assertEqual(self.observe()["action"], "navigate")
        self.assertEqual(self.r.hint["turn_deg"], 27)

    def test_short_grid_saving_is_eligible(self):
        from trail import Guide

        g = Guide(list(reversed(self.r.trail.points)))
        shorter = Guide([g.path[0], Mark(34, Pose(3, 0.3, 0), None), g.path[-1]])
        with patch("live.GridGuide.make", return_value=shorter):
            self.assertIs(
                self.r.grid_candidate(
                    g, g.path[0].pose, self.r.trail.generation, self.ids[0]
                ),
                shorter,
            )

    def test_direction_is_scoped_to_each_return(self):
        self.r.text = "去展台再去书架，原路返回，重访书架，直接返回起点"
        self.r.j.current["goal"] = "原路返回"
        self.r.j.steps.extend(
            [
                dict(kind="revisit", goal="书架"),
                dict(kind="return", goal="直接返回起点"),
            ]
        )
        self.observe()
        self.assertEqual(self.r.hint["direction"], "reverse")
        self.r.j.index = 4
        self.observe()
        self.assertEqual(self.r.hint["direction"], "home")

    def test_negative_retrace_phrases(self):
        from spatial import retrace

        for text in (
            "不要沿着原来的路线返回",
            "不必按原路线返回",
            "do not retrace the route",
            "不需要再原路返回",
        ):
            self.assertFalse(retrace(text), text)
        self.assertTrue(retrace("沿着原来的路线返回"))

    def test_recovery_grid_uses_measured_detour_only(self):
        r = self.r
        self.observe()
        r.watch_guide = r.trail.active
        r.sent = True
        rows = self.c.feedback.track.rows
        for i in range(1, 16):
            rows.append(dict(t=1 + i * 0.05, x=3 - 0.05 * i, y=3 - 0.05 * i, yaw=-2.3))
            self.assertFalse(r.check_route())
        self.assertTrue(r.grid.permits(Pose(2.25, 2.25, 0)))
        self.assertFalse(r.grid.permits(Pose(1.5, 1.5, 0)))

    def test_model_bypass_is_not_steered_back_toward_home(self):
        from course import LocalCourse
        from trail import HomeGuide

        guide = HomeGuide(Mark(2, Pose(0, 0, 0), 2), Mark(1, Pose(4, -3, 0), 1))
        row = dict(x=0, y=0, yaw=0, t=1)
        pred = dict(
            stop=False,
            speed=[0.42, 0.03, 0.12],
            waypoints=[[0.14 * i, 0.01 * i, 0.04 * i] for i in range(1, 11)],
        )
        self.assertEqual(
            LocalCourse().command(pred, row, guide), LocalCourse().command(pred, row)
        )
        pred["stop"] = True
        self.assertEqual(LocalCourse().command(pred, row, guide), [0.0, 0.0, 0.0])

    def test_missing_departure_label_after_turn(self):
        self.r.trail.capture(
            self.c.db, self.c.site, Pose(3, 3, 1.6), self.pic, "turn", None
        )
        self.pose(3, 3, 0)
        self.observe()
        self.assertEqual(self.r.hint["direction"], "home")
        self.assertEqual(self.r.hint["turn_deg"], -135)

    def test_partial_registered_cloud_is_not_a_reason_to_retrace(self):
        import route_grid

        def build(*a, **kw):
            g = route_grid.build_grid(*a, **kw)
            g.sources.append("unrelated")
            return g

        with patch("live.build_grid", side_effect=build):
            self.observe()
        self.assertEqual(self.r.hint["direction"], "home")

    def test_departure_progress_reattaches_recovery_route(self):
        self.observe()
        r = self.r
        r.watch_guide = r.trail.active
        r.sent = True
        for i in range(1, 24):
            self.c.feedback.track.rows.append(
                dict(t=1 + 0.05 * i, x=3 + 0.05 * i, y=3 + 0.05 * i, yaw=0.8)
            )
            with patch.object(r, "brake"):
                if r.check_route():
                    break
        self.assertTrue(r.route_failure())
        self.assertFalse(r.j.done)
        with (
            patch.object(r, "await_stop"),
            patch.object(r, "frame_after", return_value=(1 + 0.05 * i, self.pic)),
        ):
            self.assertTrue(r.replan_route(1, "进展不足"))
        self.assertEqual(r.trail.active.path[-1].node, self.ids[0])
        self.assertEqual(r.j.index, 2)

    def test_turn_away_rechecks_known_obstacles(self):
        self.observe()
        r = self.r
        r.watch_guide = r.trail.active
        r.sent = True
        x, y = r.grid.cell((1.0, 1.5))
        r.grid.obstacles[y, x] = 1
        self.pose(2, 3, -2.1)
        with patch.object(r, "brake") as brake:
            self.assertTrue(r.check_route())
            brake.assert_called_once()
        self.assertTrue(r.route_failure())
        self.assertFalse(r.j.done)

    def test_angular_correction_on_mild_forward_motion(self):
        from course import LocalCourse

        self.observe()
        guide = self.r.trail.active
        row = dict(x=3, y=3, yaw=-math.pi / 2 - 0.4, t=1)
        pred = dict(
            stop=False,
            speed=[0.42, 0, 0],
            waypoints=[[0.14 * i, 0, 0] for i in range(1, 11)],
        )
        speed = LocalCourse().command(pred, row, guide)
        self.assertEqual(speed[:2], [0.42, 0])
        self.assertLess(speed[2], 0)
