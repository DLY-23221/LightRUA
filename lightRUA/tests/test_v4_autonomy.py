"""Closed-loop regressions for the Dec 25 station transfer. No transport or camera."""

import time
import unittest
from unittest.mock import patch, MagicMock
import atlas
import planner
import test_departure
from live import Run
from trail import Pose


class Transfer(unittest.TestCase):
    def test_goal_meaning_survives_station_aliases(self):
        for suffix in (
            "跟前",
            "前方",
            "附近",
            "旁边",
            "前面",
            "近旁",
            "边上",
            "旁",
            "前方，停下来",
            "",
        ):
            with self.subTest(suffix=suffix):
                goal = "去往右前方白门旁的展架" + suffix
                self.assertTrue(Run.vicinity_goal(goal))
                self.assertEqual(planner.target_key(goal), "白门旁的展架")
                self.assertEqual(
                    atlas.goal_key(goal), atlas.goal_key("前往白门旁的展架附近")
                )
        for goal in (
            "穿过门前方",
            "到椅子前方 30 厘米",
            "紧贴展台",
            "绕过立柱",
            "走到椅子前并面向门",
            "穿过走廊到展架附近",
            "向前直行两米后停下",
            "对准白门",
            "在门前精确停车",
        ):
            self.assertFalse(Run.vicinity_goal(goal), goal)
        self.assertNotEqual(
            planner.target_key("白门左侧的椅子前方"),
            planner.target_key("白门右侧的椅子跟前"),
        )

    def setUp(self):
        f = self.f = test_departure.StationExit()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        ex = r.executive
        ex.enter(0, f.steps[0])
        ex.landmark.accept(dict(f.plant, action="arrived"), f.pose, f.gen, f.pic)
        r.j.index = 1
        r.j.current["goal"] = "去往右前方白门旁的展架前方"
        ex.enter(1, r.j.current)
        ex.departure = (f.pose, f.gen)
        r.watch_visual = True

    def test_first_command_and_feedback_use_same_pivot_without_creep(self):
        f = self.f
        c, r = f.c, f.r
        row = dict(t=time.monotonic(), x=3, y=-0.77, yaw=f.pose.yaw - 0.09)
        c.feedback.track.rows.append(row)
        c.last_beat = row["t"]
        c.motor = MagicMock()
        for raw in (
            [0.0031, 0.0113, 0.945],
            [0.0037, 0.0116, 0.9648],
            [0.007, -0.0056, -0.9415],
        ):
            self.assertEqual(list(r.departure_command(raw)), [0.0, 0.0, raw[2]])
            course = MagicMock()
            course.command.return_value = raw
            r.arm_plan(course, {}, row["t"], dict(t=row["t"] - 0.05), None, row["t"])
            with patch.object(r, "emit") as emit:
                r.control_tick(row["t"] + 0.01)
                self.assertEqual(list(emit.call_args.args[0]), [0.0, 0.0, raw[2]])
            self.assertFalse(r.exit_conflict)
            self.assertFalse(r.executive.translation_requested)
        arc = [0.44, 0.0, 0.9]
        self.assertEqual(r.departure_command(arc), arc)

    def test_lightnav_pivot_reaches_the_same_segment_without_reasking(self):
        f = self.f
        r, c = f.r, f.c
        r.visual_leg = True
        c.feedback.track.rows.append(
            dict(x=f.pose.x, y=f.pose.y, yaw=f.pose.yaw - 0.09, t=time.monotonic())
        )
        pred = dict(
            stop=False,
            speed=[0.0037, 0.0116, 0.9648],
            waypoints=[
                [0.00125, 0.00386, 0.3216],
                [0.00569, 0.00714, 0.638],
                [0.12195, 0.104, 0.71],
            ],
        )
        nav = MagicMock()
        nav.step.side_effect = [pred] * 3 + [dict(stop=True, speed=[0, 0, 0])]
        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch.object(r, "wait_authorization"),
            patch.object(c.engines, "open", return_value=nav) as opened,
            patch.object(r, "ask", side_effect=AssertionError("cloud")),
            patch.object(r, "emit") as emit,
        ):
            r.segment("vlnce", "Look for the blue stand, approach it and stop nearby.")
        self.assertEqual(opened.call_count, 1)
        self.assertFalse(r.exit_conflict)
        self.assertTrue(emit.called)
        for call in emit.call_args_list:
            self.assertEqual(list(call.args[0][:2]), [0, 0])
        self.assertGreater(emit.call_args_list[0].args[0][2], 0)

    def test_weak_sighting_cannot_undo_departure_scan(self):
        f = self.f
        r = f.r
        pose = Pose(f.pose.x, f.pose.y, f.pose.yaw - 0.31)
        with (
            patch.object(r.executive, "look_direction", return_value=(25, "sighting")),
            patch.object(r, "map_hint", return_value=None),
        ):
            self.assertLess(r.look_direction(f.pose, f.gen)[0], 0)
            r.replans.append((1, f.pose, "scan_right"))
            look = r.look_direction(pose, f.gen)
            self.assertTrue(look is None or look[0] < 0)
            with patch.object(r.executive, "look_direction", return_value=(25, "lock")):
                self.assertEqual(r.look_direction(pose, f.gen), (25, "lock"))


class StopEvidence(unittest.TestCase):
    def setUp(self):
        import test_parked_goal
        import cv2
        import numpy as np
        import instance

        f = self.f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)

        def jpeg(image):
            return cv2.imencode(".jpg", image)[1].tobytes()

        im = np.full((216, 384), 150, np.uint8)
        im[57:157, 170:230] = np.random.default_rng(7).integers(0, 240, (100, 60))
        f.pic = jpeg(im)
        flow = self.flow = f.r.box_flow = instance.BoxFlow(f.pic, (170, 57, 60, 100))
        flow.initial_height = 39
        flow.initial_bottom = 111
        flow.count = 14
        flow.stamp = time.monotonic() - 2
        flow.lost = flow.review_on_loss = True
        f.r.growth_origin = Pose(2, 0, 0)
        f.r.j.current["goal"] = "走到蓝色展架前方"

    def test_confirm_instance_once_when_stationary_views_align(self):
        f = self.f
        f.run_review("distant", "box_loss")
        self.assertTrue(f.r.j.done)
        self.assertEqual(f.queries, ["inspect_endpoint"])
        self.assertEqual(f.identity_checks, f.queries)
        self.assertTrue(self.flow.lost)
        self.assertTrue(
            any(
                e["kind"] == "endpoint_continuity"
                for e in f.c.db.events(f.c.site, f.r.trail.id)
            )
        )

    def test_cannot_recover_from_unrelated_or_expired_tracks(self):
        import test_parked_goal

        f = self.f
        self.assertIsNone(self.flow.stop_alignment(test_parked_goal.picture(10), 3))
        self.assertIsNone(self.flow.stop_alignment(f.pic, 0))
        self.flow.stamp -= 30
        f.run_review("absent", "box_loss")
        self.assertFalse(f.r.j.done)

    def test_different_instance_at_same_range_cannot_pass(self):
        f = self.f
        f.run_review("distant", "box_loss", base=200)
        self.assertFalse(f.r.j.done)
        self.assertNotIn("inspect_arrival", f.queries)


class Feedback(unittest.TestCase):
    def test_new_observation_can_expand_same_side_once(self):
        import math
        import test_recovery_plan

        f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.exit_conflict = True
        key = (1, 0, r.j.current["goal"])
        with (
            patch.object(
                r.executive,
                "exit_bearing",
                side_effect=lambda p, g: math.radians(10) - p.yaw,
            ),
            patch.object(r, "map_hint", return_value=None),
        ):
            self.assertTrue(f.run_recovery())
            self.assertFalse(f.run_recovery())  # no new observation
            view = Pose(f.x, 0, f.yaw)
            r.recovery_history.after(key, view, time.monotonic() + 1, False)
            self.assertTrue(f.run_recovery())
            self.assertLess(math.degrees(f.yaw), -40)
            self.assertEqual(f.actions, ["turn", "turn"])
            self.assertEqual(r.j.index, 1)
            r.recovery_history.after(
                key, Pose(f.x, 0, f.yaw), time.monotonic() + 2, False
            )
            self.assertFalse(f.run_recovery())

    def test_negative_identity_recrops_with_new_frame_after_cloud_latency(self):
        f = StopEvidence()
        f.setUp()
        self.addCleanup(f.doCleanups)
        flow = f.flow
        f = f.f
        r = f.r
        r.park_goal("box_loss")
        start = time.monotonic()
        flow.stamp = start - 2
        asked = []

        def ask(name, ctx, images):
            self.assertEqual(name, "inspect_endpoint")
            self.assertTrue(ctx.get("identity_only"))
            asked.append(ctx.get("detail_x"))
            return dict(
                same_visible=len(asked) == 2, target_x=520, base_y=712, evidence="展架"
            )

        with (
            patch.object(
                r, "frame", side_effect=lambda: (start + len(asked) * 5, f.pic)
            ),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("moved")),
        ):
            r.execute()
        self.assertTrue(r.j.done)
        self.assertEqual(asked, [None, 521])

    def test_decision_metrics_separate_observation_from_movement(self):
        import harness
        from audit_qwen import review_stats

        events = [
            dict(
                kind="departure_conflict",
                bearing_deg=4.2,
                rejected=[0.0037, 0.0116, 0.9648],
            ),
            dict(kind="departure_conflict", bearing_deg=0, rejected=[0.43, 0.01, 0.02]),
            dict(kind="endpoint_continuity"),
            dict(kind="scan_extended"),
            dict(kind="departure_pivot"),
        ]
        metrics = harness.summary(events)
        self.assertEqual(metrics["pivots"], 1)
        self.assertEqual(metrics["scan_extensions"], 1)
        self.assertEqual(metrics["continuity"], 1)
        self.assertEqual(review_stats(events)["pivot_conflicts"], 1)
        self.assertEqual(review_stats(events)["translation_conflicts"], 1)

    def test_no_provisional_place_on_contradictory_stop(self):
        import test_qwen_review

        f = test_qwen_review.Stop()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.review(False, shifted=True)
        c = f.fixture.c
        self.assertEqual(len(c.db.view(c.site)["nodes"]), 1)
