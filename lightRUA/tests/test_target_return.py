import json
import math
import unittest
from unittest.mock import patch

import adapters
from atlas import Transform
from live import Live, Run
from planner import Journey
from trail import Pose


class Field(unittest.TestCase):
    def setUp(self):
        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = c.worker = Run(c)
        self.db = c.db.db
        self.pic = pic = adapters.sample()
        r.text = "去展台，走向蓝色服务柜，再回到起点"
        a, b, d = self.nodes = [
            c.db.save(c.site, n, pic) for n in ("入口", "展台", "蓝色服务柜")
        ]
        r.j = Journey(
            [
                dict(kind="go", goal="前往展台"),
                dict(kind="go", goal="走向蓝色服务柜"),
                dict(kind="return", goal="回到起点"),
            ],
            a,
        )
        r.j.index = 2
        r.here = d
        r.executive.enter(2, r.j.current)
        r.trail.bind(c.feedback.track.generation)
        for x, y, node in [
            (0, 0, a),
            (1, 0, None),
            (2, 0, b),
            (3, 0, None),
            (4, 0, None),
            (5, 0, None),
            (6, 0, None),
            (6, 1, None),
            (5, 1, None),
            (4, 1, d),
        ]:
            r.trail.capture(
                c.db, c.site, Pose(x, y, 0), pic, "place" if x else "start", node
            )
        c.feedback.track.rows.append(dict(t=1, x=4, y=1, yaw=math.pi))

    def demo(self, missing=False, bad=False):
        site = self.c.site
        self.db.execute(
            "insert into demos values(?,?,?,?,?)",
            (site, "demo", "now", "...", "complete"),
        )
        names = "前往展台 → 前往门旁蓝色服务柜 → 返回起点"
        self.db.execute(
            "insert into demo_routes values(?,?,?,?,?)",
            (site, "demo", names, "[21,41]" if missing else "[21,41,81]", "replay"),
        )
        for i in range(81):
            x = i / 10 if i < 40 else (80 - i) / 10
            y = max(0, (i - 20) / 20) if i < 40 else (80 - i) / 40
            o = dict(
                x=x + 10,
                y=y + 2,
                t=i / 10,
                yaw=0,
                speed=0,
                omega=0,
                error=0,
                pub=1 + (bad and i > 56),
            )
            self.db.execute(
                "insert into demo_frames values(?,?,?,?,?,?)",
                (site, "demo", i + 1, json.dumps(dict(odom=o)), self.pic, None),
            )
        self.db.commit()

    def assert_training_isolated(self, score=54):
        r = self.r
        queries = []
        self.db.set_trace_callback(queries.append)
        try:
            with (
                patch("spatial.score", return_value=score),
                patch.object(r, "frame", return_value=(1, self.pic)),
                patch.object(r, "ask", side_effect=AssertionError("cloud")),
            ):
                r.observe(self.nodes[0])
        finally:
            self.db.set_trace_callback(None)
        self.assertEqual(
            [q.split(" FROM ")[0][:60] for q in queries if "demo" in q.lower()], []
        )
        self.assertNotIn("demo", r.grid.sources)
        self.assertEqual(r.trail.active.path[-1].node, self.nodes[0])
        self.assertFalse(any(e["kind"] == "taught_return" for e in r.pending))

    def test_complete_teleoperation_never_supplies_a_shortcut(self):
        self.demo()
        self.assert_training_isolated()

    def test_discontinuous_recording_not_accepted(self):
        self.demo(bad=True)
        self.assert_training_isolated()

    def test_no_inferred_return_from_partial_demo(self):
        self.demo(missing=True)
        self.assert_training_isolated()

    def test_other_visual_start_rejected(self):
        self.demo()
        self.assert_training_isolated(0)

    def test_rotation_stall_updates_heading_before_blacklisting_only_exit(self):
        r = self.r
        with (
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(
                r,
                "ask",
                return_value=dict(
                    action="help", match=0, scene="?", evidence="?", instruction="Stop."
                ),
            ),
        ):
            r.observe(self.nodes[0])
        r.rotated = True
        with patch.object(r, "frame_after", return_value=(1.05, self.pic)):
            self.assertTrue(r.recover_plan({}, 1, self.pic, "转向后平移进展不足"))
            self.assertFalse(r.grid.excluded.any())
            self.assertFalse(r.route_exhausted)
            self.assertEqual(r.j.index, 2)

    def test_prior_stops_require_two_independent_sites_of_observation(self):
        from route_memory import approach

        for r in ("a", "b"):
            self.c.db.add_frame(
                self.c.site, r, Pose(6, -3, 0), "place", self.nodes[2], self.pic
            )
            self.c.db.append_events(
                self.c.site,
                r,
                [dict(kind="verified", node=self.nodes[2], goal="去往蓝色服务柜")],
            )
        args = (self.db, self.c.site, "走向蓝色服务柜", Pose(0, 0, 0), 760)
        self.assertIsNone(approach(*args, {"a": Transform()}))
        self.assertIsNone(approach(*args, {"a": Transform(), "b": Transform(0, 3)}))
        self.assertIsNotNone(approach(*args, {"a": Transform(), "b": Transform()}))
        self.assertIsNone(
            approach(*args[:-1], 120, {"a": Transform(), "b": Transform()})
        )

    def test_decisive_departure_from_target_opens_new_observation_not_arrival(self):
        from route_memory import Approach

        p = Approach((7.4, -5), Pose(3, -1.9, -0.5))
        for x, y, a in [(4, -2.4, -0.5), (4.9, -2.9, -0.3), (5.8, -3, 0.14)]:
            self.assertFalse(p.update(Pose(x, y, a)))
        self.assertTrue(p.update(Pose(6.2, -2.97, 0.1)))
        self.assertFalse(Approach((6, 0), Pose(0, 0, 0)).update(Pose(0, 0, 2)))

    def test_external_heading_change_consumes_one_watch_without_advancing(self):
        r = self.r
        r.j.index = 1
        r.visual_leg = True
        r.hint_pose = Pose(0, 0, 0)
        r.direct_maps = {"a": Transform(), "b": Transform()}
        for ref in r.direct_maps:
            self.c.db.add_frame(
                self.c.site, ref, Pose(6, -3, 0), "place", self.nodes[2], self.pic
            )
            self.c.db.append_events(
                self.c.site,
                ref,
                [dict(kind="verified", node=self.nodes[2], goal="去往蓝色服务柜")],
            )
        obs = dict(target_visible=True, target_consistent=True, target_x=760)
        r.prepare_approach(obs)
        self.assertIsNotNone(r.approach_watch)
        r.watch_visual = r.sent = True
        track = self.c.feedback.track
        with patch.object(r, "brake") as brake:
            for t, x in enumerate([4.9, 5.3], 2):
                track.rows.append(dict(t=t, x=x, y=-1, yaw=0.2))
                self.assertEqual(r.check_route(), t == 3)
            self.assertTrue(r.approach_due)
            brake.assert_called_once()
        with (
            patch.object(r, "frame", return_value=(2.9, self.pic)),
            patch.object(r, "frame_after", return_value=(3, self.pic)),
            patch.object(r.tools, "call") as call,
        ):
            r.observe_approach()
            self.assertEqual(call.call_args.args[0], "turn_relative")
            self.assertLess(call.call_args.args[1], 0)
        self.assertEqual(r.j.index, 1)
        self.assertIsNone(r.j.confirmed)
        r.prepare_approach(obs)
        self.assertIsNone(r.approach_watch)

    def test_direction_alone_does_not_identify_a_station(self):
        from evaluate_demo import same_station

        self.assertFalse(same_station("右前方展示柜", "右前方登机门"))
        self.assertFalse(same_station("左侧服务台", "右侧服务台"))
        self.assertFalse(same_station("白色大门旁的座椅", "白色大门旁的饮水机"))

    def test_damaged_demo_cannot_affect_online_return(self):
        self.demo()
        self.db.execute("update demo_frames set data='{}' where idx=65")
        self.assert_training_isolated()

    def test_no_shortcut_when_operator_asks_for_retrace(self):
        r = self.r
        r.text += "，原路返回"
        self.demo()
        with (
            patch("spatial.score", return_value=54),
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(
                r,
                "ask",
                return_value=dict(
                    action="help", match=0, scene="?", evidence="?", instruction="Stop."
                ),
            ),
        ):
            r.observe(self.nodes[0])
        self.assertFalse(any(e["kind"] == "taught_return" for e in r.pending))
        self.assertIsNone(r.grid)

    def test_rejoin_requires_contact_with_centerline_not_just_feedback_tolerance(self):
        from route_grid import Costmap

        g = Costmap([(0, 0), (3, 0)])
        g.add_track([(0, 0), (1, 0), (2, 0), (3, 0)])
        rows = [
            dict(t=0.05 * i, x=1, y=y, yaw=0) for i, y in enumerate((0.10, 0.18, 0.25))
        ]
        self.assertFalse(g.rejoin(rows, Pose(1, 0.25, 0)))
        self.assertTrue(
            g.rejoin([dict(t=-0.05, x=1, y=0, yaw=0), *rows], Pose(1, 0.25, 0))
        )
        self.assertIsNotNone(g.plan((1, 0.25), (3, 0)))
