import math
import unittest
from unittest.mock import patch

from course import LocalCourse
from relocalize import register_maps


class Localization(unittest.TestCase):
    def fixes(self, samples):
        # One registered place per metre, then turn in place and walk back.
        rows = [(i, x + 10, 1, yaw, b"rgb") for i, (x, yaw, _) in enumerate(samples)]
        cache = {
            ("r", i): (None if val is None else dict(x=val, y=0, yaw=yaw))
            for i, (_, yaw, val) in enumerate(samples)
        }
        return register_maps(rows[::-1], [("r", b"idx")], cache)

    def test_one_spurious_building_does_not_break_consensus(self):
        hits = self.fixes([(0, 0, 0), (1, 0, 1), (2, 0, 20), (3, 0, 3), (4, 0, 4)])
        self.assertIn("r", hits)
        self.assertAlmostEqual(hits["r"][0].x, 10)
        self.assertEqual(len(hits["r"][1]), 4)

    def test_disagreement_on_current_frame_does_not_reuse_previous_fit(self):
        self.assertNotIn("r", self.fixes([(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 0, 20)]))

    def test_turn_is_bridged_but_a_long_or_discontinuous_dropout_is_not(self):
        base = [(0, 0, 0), (1, 0, 1), (2, 0, 2)]
        self.assertIn(
            "r", self.fixes(base + [(2, 1.6, None), (2, 3.14, None), (1, 3.14, None)])
        )
        self.assertNotIn("r", self.fixes(base + [(5, 0, None)]))
        self.assertNotIn("r", self.fixes(base + [(2, 0, None)] * 5))
        self.assertIn(
            "r", self.fixes(base + [(2, 3.14, None), (1, 3.14, 1), (0, 3.14, 0)])
        )


class Control(unittest.TestCase):
    def pred(self, sign, yaw=0.12):
        return dict(
            stop=False,
            speed=[0.42, 0.03 * sign, yaw * sign],
            waypoints=[
                [0.14 * i, 0.01 * i * sign, yaw * i / 3 * sign] for i in range(1, 11)
            ],
        )

    def test_alternating_new_bends_are_damped_without_speed_loss_or_phase_lag(self):
        co = LocalCourse()
        row = dict(x=0, y=0, yaw=0)
        issued = []
        for i, sign in enumerate([1, -1, 1, -1, -1, -1]):
            p = self.pred(sign)
            cmd = co.command(p, dict(row, x=0.1 * i, t=i * 0.30))
            self.assertEqual(cmd[0], 0.42)
            self.assertEqual(math.copysign(1, cmd[2]), sign)
            issued.append(cmd)
        self.assertLess(max(abs(cmd[2]) for cmd in issued[1:4]), 0.1)
        self.assertLess(abs(issued[1][1]), 0.03)
        self.assertEqual(issued[-1], self.pred(-1)["speed"])

    def test_repeated_ticks_do_not_accumulate_filter_delay(self):
        co = LocalCourse()
        row = dict(x=0, y=0, yaw=0, t=0)
        co.command(self.pred(1), row)
        p = self.pred(-1)
        v = co.command(p, dict(row, t=0.3))
        self.assertLess(abs(v[2]), 0.1)
        for t in [0.4, 0.5, 0.6]:
            self.assertEqual(co.command(p, dict(row, t=t)), v)
        self.assertEqual(co.command({"stop": True}, row), [0, 0, 0])
        self.assertEqual(
            co.command(self.pred(1), dict(row, t=0.7)), self.pred(1)["speed"]
        )

    def test_large_turn_or_gap_is_never_smoothed(self):
        co = LocalCourse()
        row = dict(x=0, y=0, yaw=0, t=0)
        co.command(self.pred(1), row)
        self.assertEqual(
            co.command(self.pred(-1), dict(row, t=5)), self.pred(-1)["speed"]
        )
        pivot = dict(
            stop=False,
            speed=[0, 0, 0.8],
            waypoints=[[0, 0, 0.26 * i] for i in range(1, 11)],
        )
        self.assertEqual(co.command(pivot, dict(row, t=5.1)), [0, 0, 0.8])


class Occupancy(unittest.TestCase):
    def test_lost_sequence_must_reacquire_baseline(self):
        self.assertFalse(
            Localization().fixes(
                [(0, 0, 0), (1, 0, 1), (2, 0, 2)] + [(2, 0, None)] * 5 + [(2, 0, 2)]
            )
        )

    def test_does_not_jump_between_close_parallel_legs(self):
        from route_grid import Costmap

        g = Costmap([(0, 0), (2, 0.3)])
        g.add_track([(0, 0), (1, 0), (2, 0), (2, 0.3), (1, 0.3), (0, 0.3)])
        path = g.plan((0, 0), (0, 0.3))
        self.assertGreater(max(x for x, y in path), 1.7)

    def test_unknown_and_corner_cut_are_closed(self):
        from route_grid import Costmap

        g = Costmap([(0, 0), (3, 0)])
        g.add_track([(0, 0), (3, 0)])
        self.assertIsNone(g.plan((0, 0), (3, 0)))
        g.measured[4, 4] = g.measured[5, 5] = 1
        g.centre[:] = g.measured
        self.assertIsNone(g.plan(g.xy((4, 4)), g.xy((5, 5))))

    def test_floor_enables_shortcut_obstacle_and_unknown_remove_it(self):
        from route_grid import Costmap

        g = Costmap([(0, 0), (3, 0)])
        floor = [(x / 20, y / 20, -0.5) for x in range(-12, 73) for y in range(-12, 13)]
        g.add_cloud(floor)
        path = g.plan((0, 0), (3, 0))
        self.assertTrue(path)
        self.assertAlmostEqual(sum(map(math.dist, path, path[1:])), 3)
        g.add_cloud(floor + [(1.5, y / 20, -0.15) for y in range(-12, 13)])
        self.assertIsNone(g.plan((0, 0), (3, 0)))
        self.assertTrue(g.overlay()["png"].startswith("data:image/png;base64,"))
        g = Costmap([(0, 0), (3, 0)])
        g.add_cloud([p for p in floor if abs(p[0] - 1.5) > 0.07])
        self.assertIsNone(g.plan((0, 0), (3, 0)))

    def test_replanning_uses_other_branch_and_never_reopens_blocked_cells(self):
        from route_grid import Costmap

        g = Costmap([(0, 0), (3, 0), (3, 2)])
        g.add_track([(0, 0), (1, 0), (2, 0), (3, 0)])
        g.add_track([(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0)])
        self.assertLess(max(y for x, y in g.plan((0, 0), (3, 0))), 0.1)
        g.exclude((0.65, 0))
        self.assertGreater(max(y for x, y in g.plan((0, 0), (3, 0))), 1.7)
        g.exclude((0, 0.65))
        self.assertIsNone(g.plan((0, 0), (3, 0)))


class Dispatch(unittest.TestCase):
    def setUp(self):
        import adapters
        from live import Live, Run
        from planner import Journey

        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        c.worker = self.r = r = Run(c)
        self.pic = adapters.sample()
        self.a, self.d = [
            c.db.save(c.site, name, self.pic) for name in ("起点", "展台")
        ]
        r.j = Journey(
            [dict(kind="go", goal="展台"), dict(kind="return", goal="返回起点")], self.a
        )
        r.j.index = 1
        r.here = self.d
        r.executive.enter(1, r.j.current)
        c.feedback.track.rows.append(dict(t=1, x=3, y=0, yaw=math.pi))
        from trail import Mark, Pose

        # A loop at a crossing, start and finish joined by a measured section.
        pts = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (3, 1),
            (3, 2),
            (2, 2),
            (1, 2),
            (0, 2),
            (0, 1),
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
        ]
        r = self.r
        r.trail.points = [
            Mark(
                100 + i,
                Pose(x, y, 0),
                self.a if i == 0 else self.d if i == len(pts) - 1 else None,
            )
            for i, (x, y) in enumerate(pts)
        ]
        r.trail.bind(self.c.feedback.track.generation)
        r.text = "返回起点"

    def observe(self):
        r = self.r
        with (
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(
                r,
                "ask",
                return_value=dict(
                    action="help", match=0, instruction="Stop.", evidence="?", scene="?"
                ),
            ),
        ):
            r.observe(self.a)

    def test_written_retrace_and_negated_retrace_are_distinct(self):
        from spatial import retrace

        for line in (
            "沿走过的路线返回起点",
            "沿着来路返回",
            "按刚才的路线回到出发点",
            "原路返回",
        ):
            self.assertTrue(retrace(line), line)
        for line in (
            "不需要沿走过的路线返回起点",
            "不必沿着来路返回",
            "不走原路",
            "不用原路返回",
        ):
            self.assertFalse(retrace(line), line)

    def test_execute_replan_uses_new_route_and_same_step_after_stop(self):
        from live import NEW_VIEW

        self.observe()
        r = self.r
        with (
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(r, "frame_after", return_value=(1.01, self.pic)),
            patch.object(
                r,
                "ask",
                side_effect=AssertionError(
                    "No cloud action needed for measured detour"
                ),
            ),
        ):
            result = r.recover_plan({}, 1, self.pic, "平移停滞")
            self.assertEqual(result, NEW_VIEW)
            obs, _, _ = r.observe(self.a, result)
            self.assertEqual(obs["action"], "align")
            self.assertEqual(r.j.index, 1)
            self.assertLess(r.hint["turn_deg"], -60)
            self.assertFalse(r.j.confirmed)
            r.flush()
            self.assertTrue(
                self.c.db.db.execute(
                    "select count(*) from run_events where run=?", (r.trail.id,)
                ).fetchone()[0]
            )

    def test_explicit_reverse_is_preserved(self):
        self.r.text = "原路返回"
        self.observe()
        self.assertEqual(len(self.r.trail.active.path), 14)

    def test_dispatch_and_replan_preserve_destination_and_never_send_motion(self):
        r = self.r
        self.observe()
        from route_grid import GridGuide

        self.assertIsInstance(r.trail.active, GridGuide)
        self.assertLess(len(r.trail.active.path), 5)
        self.assertTrue(self.c.spatial_view()["costmap"])
        with (
            patch.object(r, "await_stop"),
            patch.object(r, "frame_after", return_value=(1, self.pic)),
            patch.object(
                r.tools, "call", side_effect=AssertionError("no motion in planner")
            ),
        ):
            self.assertTrue(r.recover_plan({}, 1, self.pic, "无进展"))
            self.assertGreater(max(m.pose.y for m in r.trail.active.path), 1.7)
            self.assertEqual(r.trail.active.path[-1].node, self.a)
            self.assertEqual(r.j.index, 1)
            self.assertFalse(r.recover_plan({}, 1, self.pic, "另一方向也失败"))
            self.assertTrue(r.route_exhausted)

    def test_departure_from_grid_recovers_only_over_measured_recent_positions(self):
        r = self.r
        self.observe()
        r.watch_guide = r.trail.active
        track = self.c.feedback.track
        track.rows.extend(
            [dict(t=1 + 0.05 * i, x=3, y=-0.05 * i, yaw=math.pi) for i in range(1, 6)]
        )
        self.assertTrue(r.check_route())
        self.assertTrue(r.grid_deviation)
        self.assertIsNone(r.plan)
        with patch.object(r, "frame_after", return_value=(1.25, self.pic)):
            self.assertTrue(r.recover_plan({}, 1, self.pic, "离开走廊"))
        self.assertEqual(r.trail.active.path[-1].node, self.a)
        self.assertTrue(r.grid.permits(r.trail.active.path[0].pose))

    def test_stationary_feedback_cannot_evict_grid_exit_trace(self):
        r = self.r
        self.observe()
        r.watch_guide = r.trail.active
        track = self.c.feedback.track
        track.rows.extend(
            dict(t=1 + 0.05 * i, x=3, y=-0.05 * i, yaw=math.pi) for i in range(1, 6)
        )
        self.assertTrue(r.check_route())
        self.assertTrue(r.grid_deviation)
        # The stop/settle interval pushes the last centre cell out of the 30-row window.
        track.rows.extend(
            dict(t=1.25 + 0.05 * i, x=3, y=-0.25, yaw=math.pi) for i in range(1, 32)
        )
        with patch.object(r, "frame_after", return_value=(2.8, self.pic)):
            self.assertTrue(r.recover_plan({}, 1, self.pic, "偏离栅格路径"))
        self.assertEqual(r.trail.active.path[-1].node, self.a)

    def test_interrupted_feedback_cannot_bridge_grid_exit_trace(self):
        r = self.r
        self.observe()
        r.watch_guide = r.trail.active
        track = self.c.feedback.track
        track.rows.extend(
            dict(t=1 + 0.05 * i, x=3, y=-0.05 * i, yaw=math.pi) for i in range(1, 6)
        )
        self.assertTrue(r.check_route())
        track.rows.extend(
            dict(t=3 + 0.05 * i, x=3, y=-0.25, yaw=math.pi) for i in range(30)
        )
        with patch.object(r, "frame_after", return_value=(4.45, self.pic)):
            self.assertFalse(r.recover_plan({}, 1, self.pic, "偏离栅格路径"))
        self.assertTrue(r.route_exhausted)

    def test_repeated_model_stop_far_from_endpoint_not_persisted_across_progress(self):
        self.observe()
        r = self.r
        r.stops = 1
        self.assertFalse(r.route_failure())
        self.assertFalse(r.route_failure())
        r.stops = 2
        self.assertTrue(r.route_failure())
        self.c.feedback.track.rows[-1].update(x=0.5)
        r.stops = 3
        self.assertFalse(r.route_failure())

    def test_restart_does_not_apply_grid_after_odometry_reset(self):
        self.observe()
        r = self.r
        r.trail.generation = -1
        with patch.object(r, "frame_after", return_value=(1, self.pic)):
            self.assertFalse(r.recover_plan({}, 1, self.pic, "受阻"))
        self.assertFalse(r.grid.excluded.any())

    def test_grid_competes_with_other_verified_routes(self):
        # A verified route can still beat a longer grid candidate.
        # Keep geometry continuous and ensure both candidates are considered.
        with patch.object(
            self.c.db.spatial, "registered_return", return_value=None
        ) as other:
            self.observe()
            other.assert_called_once()

    def test_bridged_registration_cannot_be_used_as_direct_floor_evidence(self):
        from atlas import Transform

        r = self.r
        for i, m in enumerate(r.trail.points):
            self.c.db.add_frame(
                self.c.site, r.trail.id, m.pose, "sample", m.node, self.pic
            )

        def locate(rows, indices, cache, gaps):
            self.assertEqual(len(rows), 11)
            self.assertEqual(rows[0][0] - rows[-1][0], 10)
            gaps["old"] = 2
            return {"old": (Transform(), [])}

        with (
            patch.object(self.c.db.spatial, "models", return_value=[("old", b"")]),
            patch("relocalize.register_maps", side_effect=locate),
        ):
            r.register_route()
        self.assertFalse(r.sfm_refs)
        self.assertEqual(
            next(e["odometry_gap"] for e in r.pending if e["kind"] == "map_registered"),
            2,
        )

    def test_grid_recovery_and_motion_damping_appear_in_replay(self):
        from replay_spatial import analyze

        events = [
            dict(kind="grid_replan", points=[]),
            dict(kind="grid_replan", points=[[1, 0], [2, 0]]),
            dict(kind="yaw_damping"),
        ]
        summary = analyze(events)
        self.assertEqual(summary["replans"], 2)
        self.assertEqual(summary["grid_alternatives"], 1)
        self.assertEqual(summary["yaw_damping"], 1)


class FloorEvidence(unittest.TestCase):
    def test_depth_spread_and_minor_undulation_do_not_erase_ground(self):
        from route_grid import Costmap

        g = Costmap([(0, 0), (3, 0)])
        g.add_cloud(
            [
                (x / 20, y / 20, -0.57 + 0.086 * math.sin(x / 15) + 0.006 * (x % 2))
                for x in range(-12, 73)
                for y in range(-12, 13)
            ]
        )
        self.assertTrue(g.plan((0, 0), (3, 0)))

    def test_steep_ground_is_not_a_shortcut(self):
        from route_grid import Costmap

        g = Costmap([(0, 0), (3, 0)])
        g.add_cloud(
            [
                (x / 20, y / 20, -0.64 + min(0.22, max(0, (x - 25) / 40)))
                for x in range(-12, 73)
                for y in range(-12, 13)
            ]
        )
        self.assertIsNone(g.plan((0, 0), (3, 0)))

    def test_only_current_clean_aligned_cloud_can_bridge_the_gap(self):
        import json

        import numpy as np

        from atlas import Transform
        from environment import ply
        from planner import Places
        from route_grid import GridGuide, build_grid
        from trail import Mark, Pose

        store = Places(":memory:")
        self.addCleanup(store.db.close)
        xyz = np.array(
            [
                (x / 20 + 10, y / 20, -0.6)
                for x in range(-12, 73)
                for y in range(-12, 13)
            ]
        )
        data = ply(xyz, np.zeros_like(xyz))
        path = [
            Mark(i, Pose(x, y, 0), None)
            for i, (x, y) in enumerate([(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 0)])
        ]
        db = store.db
        store.spatial.register("s", "new", {"ref": (Transform(-10, 0, 0), [])})
        db.execute(
            "insert into sfm_maps values(?,?,?,?,?,?)",
            (
                "s",
                "ref",
                json.dumps(dict(environment=dict(fusion="parallax-v2"))),
                b"",
                data,
                "",
            ),
        )

        def length(refs):
            from spatial import path_length

            grid = build_grid(db, "s", "new", path, refs)
            return path_length(GridGuide.make(grid, path[0], path[-1]).path)

        for collision in (True, False):
            db.execute(
                "insert or replace into assessments values(?,?,?)",
                (
                    "s",
                    "ref",
                    json.dumps(
                        dict(outcome="success", collision=collision, interventions=0)
                    ),
                ),
            )
            self.assertGreater(length(set()), 4)
            if collision:
                self.assertGreater(length({"ref"}), 4)
            else:
                self.assertAlmostEqual(length({"ref"}), 3)
        db.execute("delete from assessments")
        self.assertGreater(length({"ref"}), 4)
        db.execute(
            "insert into passages(site,run,a,b,first,last) values('s','ref',1,2,10,12)"
        )
        self.assertGreater(length({"ref"}), 4)
        db.execute(
            "insert into run_events(site,run,data) values('s','ref',?)",
            (json.dumps(dict(kind="verified", node=2, task_kind="go")),),
        )
        self.assertAlmostEqual(length({"ref"}), 3)
        db.execute(
            "insert into assessments values('s','ref',?)",
            (json.dumps(dict(outcome="success", collision=False, interventions=1)),),
        )
        self.assertGreater(length({"ref"}), 4)
        db.execute("delete from assessments")
        store.spatial.register("s", "new", {}, replace=True)
        self.assertGreater(length({"ref"}), 4)
