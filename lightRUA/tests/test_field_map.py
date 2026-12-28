import math
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Pose


class Field(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = c.worker = Run(c)
        r.j = Journey(
            [dict(kind="go", goal="蓝色柜台"), dict(kind="go", goal="东入口")], None
        )
        r.executive.enter(0, r.j.current)
        r.trail.bind(0)
        self.pic = adapters.sample()
        self.m = c.db.spatial

    def test_7a7c8fb3_close_side_then_independent_current_check(self):
        r, c = self.r, self.c
        p = Pose(3, 0, -0.7)
        r.sent = True
        r.stops = 1
        r.executive.landmark.accept(
            dict(target_visible=True, target_identity="蓝柜", target_x=510, base_y=500),
            Pose(0, 0, 0),
            0,
            self.pic,
        )
        r.approach_frames.append((0, 0, 9, Pose(2.3, 0, 0), self.pic))
        c.feedback.track.rows.append(dict(t=10, x=p.x, y=p.y, yaw=p.yaw))

        def ask(name, ctx, images):
            calls.append(name)
            if name == "observe":
                return dict(
                    action="help",
                    scene="大厅",
                    match=0,
                    instruction="Stop.",
                    evidence="左边缘",
                    target_visible=False,
                    sightings=[dict(step=1, image_x=625)],
                )
            if name == "inspect_endpoint":
                self.assertEqual(len(images), 2)
                return dict(
                    near_same=True, target_x=70, base_y=860, evidence="左边缘蓝柜近景"
                )
            self.assertEqual(name, "inspect_arrival")
            self.assertEqual(len(images), 1)
            return dict(proximity=verdict, evidence="独立判断")

        for verdict in ("uncertain", "near"):
            calls = []
            r.endpoint_checks.clear()
            with (
                patch.object(r, "ask", side_effect=ask),
                patch.object(
                    r,
                    "frame",
                    side_effect=[(10, self.pic), (11, self.pic), (12, self.pic)],
                ),
                patch.object(c.feedback.track, "view", return_value={"still": True}),
            ):
                obs, *_ = r.observe(None)
            self.assertEqual(calls, ["observe", "inspect_endpoint", "inspect_arrival"])
            self.assertEqual(
                obs["action"], "arrived" if verdict == "near" else "ambiguous"
            )
            self.assertEqual(r.j.index, 0)
            self.assertIsNone(c.motor)
            self.assertTrue(self.m.hint(c.site, r.trail.id, 1, "东入口", p))
        r.j.confirmed = (1, 10)
        r.sent = False
        r.reference = self.pic
        r.executive.landmark.accept(obs, p, 0, self.pic)
        c.feedback.track.rows.append(dict(t=13, x=3, y=0, yaw=-0.7))
        with (
            patch.object(
                r,
                "ask",
                return_value=dict(
                    near_same=True, target_x=70, base_y=860, evidence="近旁"
                ),
            ) as check,
            patch.object(r, "frame", return_value=(13, self.pic)),
            patch.object(c.feedback.track, "view", return_value={"still": True}),
        ):
            confirmed, stamp, image = r.observe(None)
            self.assertEqual(confirmed["action"], "arrived")
            self.assertIsNone(r.observation_issue(confirmed, None, stamp, image))
            self.assertEqual(check.call_args.args[0], "inspect_endpoint")
            self.assertEqual(len(check.call_args.args[2]), 1)

    def test_edge_arrival_advances_once_and_preserves_next_sighting(self):
        self.edge_arrival(False)

    def test_stall_at_edge_checks_before_pivot(self):
        self.edge_arrival(True)

    def edge_arrival(self, stalled):
        c, r = self.c, self.r
        pose = Pose(0, 0, 0)
        clock = 0

        def frame():
            nonlocal clock
            clock += 0.05
            c.feedback.track.rows.append(
                dict(t=clock, x=pose.x, y=pose.y, yaw=pose.yaw)
            )
            return clock, self.pic

        def drive(*args):
            nonlocal pose
            pose = Pose(2.3, 0, 0)
            t, _ = frame()
            r.approach_frames.append((0, 0, t, pose, self.pic))
            r.sent = True
            r.stops = int(not stalled)
            pose = Pose(3, 0, -0.5)
            if stalled:
                r.rotated = True
                return "recheck_course"

        class NextStation(Exception):
            pass

        def ask(name, ctx, images):
            if r.j.index == 1:
                self.assertEqual(ctx["current"]["goal"], "东入口")
                self.assertIn("exit_landmark", ctx)
                self.assertIn("prior_sighting", ctx)
                raise NextStation
            if name == "inspect_arrival":
                return dict(proximity="near", evidence="近景")
            if name == "inspect_endpoint":
                return dict(near_same=True, target_x=80, base_y=0, evidence="机身左侧")
            self.assertEqual(name, "observe")
            return dict(
                action="navigate" if not r.sent else "help",
                target_visible=not r.sent,
                match=0,
                scene="大厅",
                instruction="Walk to the blue desk and stop.",
                evidence="蓝色柜台",
                aim_x=500,
                clear_leg=True,
                target_identity="蓝柜",
                target_consistent=True,
                target_x=510,
                base_y=480,
                near_ramp=False,
                ramp_path="none",
                sightings=[dict(step=1, image_x=645)] if r.sent else [],
            )

        with (
            patch.object(r, "frame", side_effect=frame),
            patch.object(r, "segment", side_effect=drive) as move,
            patch.object(r, "ask", side_effect=ask),
            patch.object(c.feedback.track, "view", return_value={"still": True}),
        ):
            with self.assertRaises(NextStation):
                r.execute()
        self.assertEqual(move.call_count, 1)
        self.assertEqual(r.j.index, 1)
        self.assertNotEqual(r.j.start, r.j.previous_place)

    def test_map_response_is_detached_from_the_cached_route(self):
        c = self.c
        first = c.spatial_view()
        first["track"].append([10, 20])
        first["nodes"].append({"id": 7})
        self.assertFalse(c.spatial_view()["track"])
        self.assertFalse(c.spatial_view()["nodes"])

    def test_live_plan_disappears_with_stale_pose_or_wrong_epoch(self):
        import time

        c, r = self.c, self.r
        c.feedback.track.rows.append(dict(t=1, x=1, y=2, yaw=math.pi / 2))
        r.plan = dict(
            origin=Pose(1, 2, math.pi / 2),
            expiry=time.monotonic() + 5,
            pred={"waypoints": [[1, 0, 0]]},
        )
        with patch.object(c.feedback.track, "view", return_value={"fresh": True}):
            data = c.spatial_view()
            self.assertEqual(data["plan"][-1], [1, 3])
            self.assertEqual(data["robot"][:2], [1, 2])
            r.trail.generation = 9
            self.assertIsNone(c.spatial_view()["robot"])
            self.assertFalse(c.spatial_view()["plan"])
        r.trail.generation = 0
        self.assertIsNone(c.spatial_view()["robot"])

    def test_no_registration_on_reversed_order_or_bad_heading(self):
        from spatial import match_sequences

        rows = [(i, i, 0, 0, self.pic) for i in range(3)]
        bad = [(i, i, 0, 1, self.pic) for i in range(3)]
        with patch(
            "spatial.score",
            side_effect=[80, 0, 0, 0, 70, 0, 0, 0, 90] * 2
            + [0, 0, 80, 0, 70, 0, 90, 0, 0],
        ):
            self.assertIn("past", match_sequences(rows, {"past": rows}))
            self.assertFalse(match_sequences(rows, {"past": bad}))
            self.assertFalse(match_sequences(rows, {"past": rows}))

    def test_transform_and_site_isolation(self):
        d = self.c.db
        for run, coords in [("history", [(0, 0), (2, 0)]), ("now", [(10, 1), (10, 3)])]:
            for n, (x, y) in enumerate(coords, 1):
                d.add_frame("A", run, Pose(x, y, 0), "place", n, self.pic)
        self.m.note(
            "A", "history", 1, "前往东入口附近", 1, Pose(0, 0, math.pi / 4), 500
        )
        self.m.note(
            "A", "history", 1, "前往东入口附近", 2, Pose(2, 0, math.pi / 2), 500
        )
        hint = self.m.hint("A", "now", 0, "东入口", Pose(10, 1, 0))
        self.assertEqual(hint["xy"], [8, 3])
        self.assertEqual(hint["bearing_deg"], 135)
        self.assertEqual(hint["source"], "aligned")
        self.m.note("A", "history", 2, "西站台", 3, Pose(0, 0, math.pi / 4), 500)
        self.m.note("A", "now", 1, "西站台", 4, Pose(10, 3, math.pi), 500)
        self.assertEqual(
            self.m.hint("A", "now", 1, "西站台", Pose(10, 1, 0))["xy"], [8, 3]
        )
        self.m.note("A", "now", 0, "东入口", 5, Pose(10, 1, 0), 500)
        self.assertNotIn("xy", self.m.hint("A", "now", 0, "东入口", Pose(10, 1, 0)))
        self.assertIsNone(self.m.hint("B", "now", 0, "东入口", Pose(10, 1, 0)))
        self.assertIsNone(self.m.hint("A", "now", 0, "西入口", Pose(10, 1, 0)))
        d.db.execute("UPDATE route_frames SET y=10 WHERE run='now' AND node=2")
        self.assertNotIn("xy", self.m.hint("A", "now", 0, "东入口", Pose(10, 1, 0)))
