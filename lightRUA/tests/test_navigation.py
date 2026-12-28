import math
import time
import unittest
from unittest.mock import MagicMock

import adapters
from planner import Journey, Places
from trail import Mark, Pose, Trail


class Navigation(unittest.TestCase):
    def test_report_before_step_activation_keeps_future_sightings(self):
        from navigation import Executive

        ex = Executive()
        ex.note(1, 620, Pose(0, 0, 0), b"frame", 1)
        self.assertEqual(ex.context()["remembered_steps"], [2])
        ex.enter(2, dict(kind="go", goal="走廊"))
        self.assertEqual(ex.context()["remembered_steps"], [])

    def test_memory_has_direction_and_avoids_blocked_edges(self):
        db = Places(":memory:")
        self.addCleanup(db.close)
        photo = adapters.sample()
        a, b, c = [db.save("s", s, photo) for s in "ABC"]
        t = Trail()
        for x, y, n in [(0, 0, a), (1, 0, None), (1, 1, b)]:
            t.capture(db, "s", Pose(x, y, 0), photo, "place" if n else "sample", n)
        db.traversed("s", t)
        edge = db.edges("s")[0]
        self.assertEqual((edge["a"], edge["b"], edge["distance"]), (a, b, 2))
        self.assertFalse(edge["reverse"])
        self.assertEqual(len(edge["corners"]), 1)
        self.assertTrue(db.edge_photo("s", a, b))
        self.assertFalse(db.edge_photo("s", b, a))
        db.link("s", a, c)
        db.link("s", c, b)
        self.assertEqual(db.path("s", a, b), [b])
        db.block("s", a, b, t.id)
        self.assertEqual(db.path("s", a, b), [c, b])
        self.assertEqual(db.edges("other"), [])
        db.clear("s")
        self.assertEqual(db.edges("s"), [])

    def test_revisit_first_target_takes_outbound_without_detour(self):
        j = Journey([dict(kind="revisit", goal="绿植立柱")], 1)
        j.saved = {"前往绿植立柱附近": 2, "大门": 3}
        j.last = 3
        self.assertEqual(j.destination(), 2)
        t = Trail()
        t.points = [
            Mark(i, Pose(x, 0, 0), n)
            for i, (x, n) in enumerate(
                [(0, 1), (1, None), (2, 2), (3, 3), (2, None), (0.1, 1)]
            )
        ]
        self.assertEqual([m.id for m in t.select(j).path], [0, 1, 2])
        j.current["goal"] = "陌生房间"
        self.assertIsNone(j.destination())

    def test_coverage_and_budget_do_not_transfer_across_steps(self):
        from navigation import Executive

        ex = Executive()
        ex.enter(0, dict(kind="go", goal="寻找会议室"))
        self.assertEqual(ex.mode, "Explore")
        ex.visit(Pose(0, 0, 0))
        ex.visit(Pose(0.02, 0, 0))
        self.assertEqual(ex.context()["coverage"], 1)
        self.assertTrue(ex.recover("轨迹冲突"))
        self.assertTrue(ex.recover("轨迹冲突"))
        self.assertFalse(ex.recover("轨迹冲突"))
        ex.enter(1, dict(kind="return", goal="起点"))
        self.assertEqual(ex.mode, "Route Follow")
        self.assertTrue(ex.recover("轨迹冲突"))
        self.assertEqual(ex.context()["coverage"], 0)

    def test_refresh_only_on_new_telemetry_never_extends_deadline(self):
        from course import StraightCourse
        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        c.owner = "tab"
        c.last_beat = time.monotonic()
        r = c.worker = Run(c)
        c.motor = MagicMock()
        c.feedback.sending = MagicMock()
        p = dict(
            stop=False,
            speed=[0.45, 0, 0],
            waypoints=[[0.15 * i, 0, 0] for i in range(1, 11)],
        )
        row = dict(t=c.last_beat, x=0, y=0, yaw=0)
        co = StraightCourse()
        co.command(p, row)
        r.arm_plan(co, p, c.last_beat, row, None, c.last_beat)
        r.control_tick(c.last_beat)
        c.motor.send.assert_not_called()
        c.feedback.track.rows.append(dict(row, t=c.last_beat + 0.08, yaw=0.04))
        r.control_tick(c.last_beat + 0.08)
        r.control_tick(c.last_beat + 0.09)
        c.motor.send.assert_called_once()
        speed, deadline = c.motor.send.call_args.args
        self.assertLess(speed[2], 0)
        self.assertAlmostEqual(deadline, c.last_beat + 0.65)
        c.feedback.track.rows.append(dict(row, t=c.last_beat + 0.7))
        r.control_tick(c.last_beat + 0.7)
        c.motor.send.assert_called_once()
        self.assertIsNone(r.plan)

    def test_pivot_detection_includes_wrapped_yaw(self):
        from navigation import Progress

        p = Progress()
        for deg in [160, 179, -162, -140]:
            self.assertFalse(p.loop(Pose(0, 0, math.radians(deg))))
        self.assertTrue(p.loop(Pose(0.1, 0, math.radians(-95))))

    def test_sequential_localization_does_not_mix_two_stops(self):
        from navigation import Executive

        ex = Executive()
        p = Pose(0, 0, 0)
        ex.candidates([(4, 0.94), (1, 0.65)], p)
        ex.visit(p)
        self.assertEqual(ex.candidates([(1, 0.85), (4, 0.8)], p)[0][0], 4)
        self.assertEqual(ex.candidates([(1, 0.85), (4, 0.8)], Pose(2, 0, 0))[0][0], 1)

    def test_blocked_path_replans_at_confirmed_place(self):
        from unittest.mock import patch

        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        photo = adapters.sample()
        a, b, d = [c.db.save(c.site, name, photo) for name in "ABD"]
        c.db.link(c.site, a, b)
        c.db.link(c.site, a, d)
        c.db.link(c.site, d, b)
        r.here = a
        r.j = Journey([dict(kind="return", goal="起点")], b)
        answers = iter(
            [
                ("blocked", a),
                ("blocked", a),
                ("navigate", a),
                ("arrived", b),
                ("arrived", b),
            ]
        )
        seen = []

        def ask(name, ctx, images):
            seen.append(ctx["waypoints"])
            action, match = next(answers)
            return dict(
                action=action, match=match, evidence="test", scene="a", instruction="Go"
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment") as seg,
        ):
            r.execute()
        self.assertTrue(r.j.done)
        self.assertEqual(seen[2], [d, b])
        self.assertEqual(seg.call_count, 1)

    def test_visual_turn_right_is_not_forward_or_left(self):
        from navigation import approach_angle

        self.assertLess(approach_angle(725), -10)
        self.assertGreater(approach_angle(290), 10)
        self.assertEqual(approach_angle(550), 0)
        with self.assertRaises(ValueError):
            approach_angle(-1)

    def test_left_pivot_after_rightward_instruction_not_emitted(self):
        from course import forward_approach

        self.assertTrue(
            forward_approach(
                "Walk straight ahead toward the plant and stop before it leaving turning space."
            )
        )
        self.assertFalse(forward_approach("Walk straight ahead then turn left."))

    def test_single_visible_leg_before_reobserve(self):
        from navigation import Executive

        e = Executive()
        e.enter(1, dict(kind="go", goal="到大门左侧的灭火器"))
        e.visit(Pose(0, 0, 0))
        self.assertFalse(e.leg_done(Pose(0.5, 0, 0)))
        self.assertTrue(e.leg_done(Pose(2.6, 0, 0)))
        self.assertFalse(e.leg_done(Pose(-0.1, 0, 0)))

    def test_lookahead_is_step_scoped_and_rotates_with_camera(self):
        from navigation import Executive

        e = Executive()
        e.enter(0, dict(kind="go", goal="绿植"))
        e.note(1, 720, Pose(0, 0, 0), b"red", 5)
        self.assertIsNone(e.recall(Pose(0, 0, 0), 5))
        e.enter(1, dict(kind="go", goal="灭火器"))
        hint, jpeg = e.recall(Pose(0, 0, 0), 5)
        self.assertEqual(jpeg, b"red")
        self.assertLess(hint["bearing_deg"], 0)
        self.assertGreater(e.recall(Pose(0, 0, -1), 5)[0]["bearing_deg"], 0)
        self.assertNotIn("bearing_deg", e.recall(Pose(5, 0, 0), 5)[0])
        self.assertNotIn("bearing_deg", e.recall(Pose(0, 0, 0), 6)[0])
        self.assertIsNone(Executive().recall(Pose(0, 0, 0), 5))
        e.enter(2, dict(kind="go", goal="其他地点"))
        self.assertIsNone(e.recall(Pose(0, 0, 0), 5))

    def test_lost_or_obstructed_approach_cannot_continue(self):
        from navigation import Executive

        e = Executive()
        e.enter(0, dict(kind="go", goal="寻找会议室"))
        obs = dict(action="navigate", target_visible=True, clear_leg=True)
        self.assertIsNone(e.visual_issue(obs))
        self.assertEqual(e.mode, "Navigate")
        self.assertTrue(e.visual_issue(dict(obs, clear_leg=False)))
        self.assertTrue(e.visual_issue(dict(obs, target_visible=False)))
        self.assertTrue(
            e.visual_issue(dict(obs, target_visible=False, action="arrived"))
        )

    def test_second_leg_reuses_first_view_turns_and_reobserves(self):
        from unittest.mock import patch

        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = c.worker = Run(c)
        r.j = Journey(
            [dict(kind="go", goal="绿植"), dict(kind="go", goal="灭火器")], None
        )
        photo = adapters.sample()
        calls = []

        def answer(name, ctx, images):
            if name == "inspect_arrival":
                self.assertEqual(ctx, dict(goal="绿植"))
                self.assertEqual(len(images), 1)
                return dict(proximity="near", evidence="近处可见绿植")
            if name == "inspect_view":
                return dict(visible=True, near_ramp=False)
            self.assertTrue(ctx["visual_leg"])
            if len(calls) < 2:
                self.assertEqual(ctx["upcoming"], [dict(step=1, goal="灭火器")])
                result = dict(
                    action="arrived", sightings=[dict(step=1, image_x=710)], aim_x=500
                )
            else:
                self.assertLess(ctx["prior_sighting"]["bearing_deg"], 0)
                self.assertEqual(ctx["references"][-1], dict(sighting=1))
                self.assertEqual(images[-1], photo)
                result = dict(action="navigate", aim_x=715 if len(calls) == 2 else 500)
            calls.append(ctx)
            return dict(
                result,
                match=0,
                scene="图",
                target_visible=True,
                clear_leg=True,
                instruction="Go",
                evidence="图",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch("live.paired_pose", return_value=Pose(0, 0, 0)),
            patch.object(c.feedback.track, "view", return_value={"still": True}),
            patch.object(r, "ask", side_effect=answer),
            patch.object(r, "execute_turn") as turn,
            patch.object(r, "segment", side_effect=RuntimeError("mock segment")) as seg,
        ):
            with self.assertRaisesRegex(RuntimeError, "mock segment"):
                r.execute()
        self.assertEqual(len(calls), 4)
        seg.assert_called_once()
        turn.assert_called_once()
        self.assertLess(turn.call_args.args[0], 0)

    def test_distance_never_preempts_lightnav(self):
        from unittest.mock import patch

        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = c.worker = Run(c)
        r.watch_visual = True
        r.executive.visit(Pose(0, 0, 0))
        with patch.object(r, "brake") as brake:
            c.feedback.track.rows.append(dict(x=1, y=0, yaw=0))
            self.assertFalse(r.check_route())
            c.feedback.track.rows.append(dict(x=2.1, y=0, yaw=0))
            self.assertFalse(r.check_route())
            c.feedback.track.rows.append(dict(x=14, y=2, yaw=1))
            self.assertFalse(r.check_route())
            brake.assert_not_called()

    def test_ramp_direction_requires_fresh_consensus(self):
        from navigation import Executive

        ex = Executive()
        ex.enter(1, dict(kind="go", goal="灭火器"))
        obs = dict(
            action="navigate",
            target_visible=True,
            clear_leg=True,
            aim_x=560,
            near_ramp=True,
        )
        self.assertTrue(ex.visual_issue(obs, 1))
        self.assertTrue(ex.visual_issue(obs, 1))
        self.assertTrue(ex.visual_issue(dict(obs, aim_x=620), 2))
        self.assertIsNone(ex.visual_issue(dict(obs, aim_x=625), 3))
        self.assertTrue(ex.visual_issue(obs, 4))

    def test_old_photo_never_proves_target_is_visible_now(self):
        from unittest.mock import patch

        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = c.worker = Run(c)
        r.j = Journey(
            [dict(kind="go", goal="绿植"), dict(kind="go", goal="灭火器")], None
        )
        r.j.index = 1
        r.executive.note(1, 720, Pose(0, 0, 0), b"old", 5)
        photo = adapters.sample()

        def answer(name, ctx, images):
            if name == "inspect_view":
                self.assertEqual(images, [photo])
                self.assertEqual(set(ctx), {"current"})
                return dict(visible=False, near_ramp=False)
            return dict(
                action="navigate",
                scene="车轮",
                match=0,
                aim_x=500,
                target_visible=True,
                clear_leg=True,
                instruction="Go",
                evidence="灭火器",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch("live.paired_pose", return_value=Pose(0, 0, 0)),
            patch.object(r, "ask", side_effect=answer),
            patch.object(
                r, "segment", side_effect=AssertionError("stale command")
            ) as seg,
        ):
            self.assertIn("未完成", r.execute())
            seg.assert_not_called()
