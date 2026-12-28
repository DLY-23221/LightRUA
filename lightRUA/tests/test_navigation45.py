"""Regression cases for the December 25 field runs, without hardware."""

import math
import unittest
from unittest.mock import patch

import test_parked_goal

import streams
from trail import Pose


class Field(unittest.TestCase):
    def setUp(self):
        fixture = self.f = test_parked_goal.Parked()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.r = fixture.r


class Launch(Field):
    def test_plain_go_has_no_stale_hint(self):
        self.assertIsNone(self.r.hint_pose)

    def test_plain_object_gets_visual_observation_without_initial_detection(self):
        import time

        r = self.r
        r.c.use_world = False
        r.text = r.j.current["goal"] = "前往前方坐着的人附近"
        r.executive.landmark.identity = r.executive.landmark.photo = None
        r.executive.landmark.last_ray = None
        with (
            patch.object(
                r, "frame", side_effect=lambda: (time.monotonic(), self.f.pic)
            ),
            patch.object(r, "ask", side_effect=InterruptedError) as ask,
            patch("live.paired_pose", return_value=self.f.pose),
            patch.object(self.f.track, "view", return_value={"still": True}),
            self.assertRaises(InterruptedError),
        ):
            r.observe(None)
        self.assertTrue(ask.call_args.args[1].get("visual_leg"))

    def test_monitor_gap_records_both_clocks(self):
        import time

        c = self.f.c
        c.active = c.driving = c.run_ready = True
        c.authorized = False
        c.owner = "me"
        c.pulse = 0
        sent = int(time.time() * 1000)
        c.command("authorize", "me", version=c.version, pulse=1, sent_ms=sent)
        self.assertEqual(c.last_pulse_info["sent_ms"], sent)
        self.assertGreaterEqual(c.last_pulse_info["received_ms"], sent)
        self.assertNotIn("owner", c.last_pulse_info)

    def test_stop_intent_preserves_raw_decode(self):
        for intent in ("stop", "wait"):
            data = streams.stop_evidence(
                dict(stop=True, model_stop=False, apos_state=intent)
            )
            self.assertFalse(data["model_stop"])
            self.assertTrue(data["effective_stop"])
            self.assertEqual(data["stop_intent"], intent)
        self.assertIsNone(streams.stop_evidence(None)["model_stop"])


class Continuous(Field):
    def test_bracket_silhouette_excludes_fixed_hardware_only(self):
        import instance

        self.assertTrue(
            list(instance.Growth.components(test_parked_goal.picture(10, 290), 120))
        )
        self.assertFalse(
            list(instance.Growth.components(test_parked_goal.picture(10, 343), 120))
        )

    def test_queries(self):
        import vocabulary

        for text, label in [
            ("去往右前方白门旁红色灭火器跟前", "red fire extinguisher"),
            ("前往前方坐着的人附近", "person"),
            ("自主探索，找到一辆小车并走到其跟前停下", "cart"),
            ("自主探索寻找一间会议室，走到其门口停下", "doorway"),
            ("去柱子旁的背包", "backpack"),
            ("去椅子和桌子", None),
            ("去第二把椅子", None),
            ("去白门旁的未知设备", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(vocabulary.query_label(text), label)

    def test_build_during_approach(self):
        r = self.r
        r.reference = self.f.pic
        r.hint_pose = self.f.pose
        r.visual_leg = r.watch_visual = True
        r.prepare_approach(
            dict(target_visible=True, target_consistent=True, target_x=534, base_y=510)
        )
        self.assertIsNone(r.growth)
        for stamp in (1.0, 1.4):
            jpg = test_parked_goal.picture(10)
            r.approach_frames.append((0, r.trail.generation, stamp, self.f.pose, jpg))
            r.check_growth(stamp, jpg)
        self.assertIsNotNone(r.growth)
        self.assertFalse(r.growth.lost)
        self.assertFalse(r.route_hit)

    def test_retry_owner_and_tint(self):
        import instance

        retry = instance.TrackSeed((0, 2), self.f.pose, 534, 510, "红色背包")
        self.assertIsNone(
            retry.acquire(
                (0, 3), self.f.pose, test_parked_goal.picture(10, color=(0, 0, 235))
            )
        )
        self.assertIsNone(
            retry.acquire((0, 2), self.f.pose, test_parked_goal.picture(10))
        )
        self.assertIsNotNone(
            retry.acquire(
                (0, 2), self.f.pose, test_parked_goal.picture(10, color=(0, 0, 235))
            )
        )


class Endpoints(Field):
    def test_door_stops_before_crossing(self):
        import intent

        obs = dict(
            action="navigate",
            target_consistent=False,
            scene="敞开门框内可见成排桌椅",
            evidence="门口本体清晰，无法确认会议室文字",
            base_y=967,
            target_x=528,
        )
        goal = "自主探索寻找一间会议室，走到其门口停下"
        self.assertEqual(intent.entry_decision(goal, obs, True), "threshold")
        self.assertEqual(intent.entry_decision("去301会议室门口", obs, True), "inspect")
        self.assertEqual(
            intent.entry_decision(goal, dict(obs, scene="门口，里面是卫生间"), True),
            "inspect",
        )
        self.assertIsNone(intent.entry_decision("进入会议室", obs, True))
        self.assertIsNone(intent.entry_decision("去会议室门口旁的椅子", obs, True))
        self.assertIsNone(intent.entry_decision(goal, obs, False))

    def test_functional_entrance_evidence_does_not_override_identity(self):
        import intent
        import planner

        goal = "找到一间实验室走到其门口停下"
        obs = dict(
            scene="门框内有实验台",
            base_y=912,
            target_x=455,
            entry_side="outside",
            room_evidence="compatible",
            target_consistent=False,
        )
        self.assertEqual(intent.entry_decision(goal, obs, True), "threshold")
        self.assertEqual(
            intent.entry_decision("去A101实验室门口", obs, True), "inspect"
        )
        for change in [
            dict(entry_side="inside"),
            dict(room_evidence="contradicted"),
            dict(entry_side="unknown"),
        ]:
            self.assertEqual(
                intent.entry_decision(goal, dict(obs, **change), True), "inspect"
            )
        self.assertIn(
            "entry_side",
            planner.goal_observation(dict(current=dict(goal=goal)))[1]["properties"],
        )

    def test_short_motion_without_stop_suffix(self):
        for text in ("前往一小段距离", "前进一小段距离"):
            self.r.text = text
            self.assertTrue(self.r.short_forward())
        self.r.text = "前进一段到走廊尽头"
        self.assertFalse(self.r.short_forward())

    def test_translated_stop_needs_two_independent_cues(self):
        import cv2
        import numpy as np

        import instance

        pixels = np.random.default_rng(0).integers(0, 255, (216, 384), dtype="uint8")

        def encode(a):
            return cv2.imencode(".jpg", a)[1].tobytes()

        flow = instance.BoxFlow(encode(pixels), (104, 119, 54, 24))
        flow.near = True
        flow.count = 12
        moved = encode(np.roll(pixels, -13, axis=1))
        self.assertTrue(flow.supports_stop(moved, 306, 662))
        self.assertFalse(flow.supports_stop(moved, 500, 662))
        self.assertFalse(flow.supports_stop(encode(np.zeros_like(pixels)), 306, 662))


class Loop(Field):
    def test_range_tier_isolation(self):
        import route_memory

        g = route_memory.GoalEstimate()
        g.observe(1, dict(xy=[2, 0], inliers=2))
        self.assertIsNone(g.xy)
        self.assertEqual(g.progress(1), (2, 0))
        self.assertIsNone(g.progress(2))
        g.observe(1, dict(xy=[5, 0], inliers=2))
        self.assertIsNone(g.progress(1))

    def test_projection_without_a_map(self):
        import harness

        views = harness.ObservationWindow()
        for i, y in enumerate((-1, -0.4, 0.3, 1.1)):
            x = 500 + 10 * math.degrees(math.atan2(y, 3))
            views.add("a", i, Pose(0, y, 0), x, 9 + 3 * i)
        self.assertAlmostEqual(views.estimate("a")[0], 3, places=1)
        self.assertIsNone(views.estimate("b"))
        self.assertIsNone(views.estimate("a", 4.2))
        self.assertEqual(views.observer("a"), (0, 1.1))
        views.add("b", 5, Pose(0, 1, 0), 500, 20)
        self.assertIsNone(views.observer("a"))

    def test_reacquisition_does_not_mix_rays_or_scale(self):
        import harness

        w = harness.ObservationWindow()
        w.add(1, 1, Pose(0, 0, 0), 500, 12)
        w.add(1, 1.3, Pose(0.5, 0.2, 0), 517, 15)
        w.interrupt()
        self.assertFalse(w.rays)
        self.assertIsNone(w.estimate(1))
        self.assertIsNotNone(w.observer(1))

    def test_range_evidence_change_is_not_overshoot(self):
        import harness

        m = harness.Monitor()
        for i, x in enumerate((0, 0.2, 0.4, 0.6)):
            m.observe(
                1,
                i * 0.4,
                Pose(x, 0, 0),
                0.4,
                (0.7, 0) if i < 3 else (1.6, 0),
                None,
                source="map" if i < 3 else "moving_track",
            )
        self.assertNotEqual(m.state, "overshot")
        self.assertAlmostEqual(m.travel, 0.6)

    def test_local_recovery_restores_observation_bearing(self):
        import test_recovery_plan

        f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        key = (r.j.index, r.c.feedback.track.generation, r.j.current["goal"])
        r.window.add(key, 0.01, Pose(0, 0, 0.6), 500, 48)
        self.assertTrue(f.run_recovery("目标离开视野"))
        self.assertIn("advance", f.actions)
        self.assertAlmostEqual(math.remainder(f.yaw, math.tau), 0.6, delta=0.05)
        self.assertEqual(r.j.index, 1)

    def test_coasting_distance_and_frame_delay_affect_only_measured_approach(self):
        import harness

        rows = [
            dict(t=t, x=x, y=0, speed=v, yaw=0)
            for t, x, v in [(1, 0, 0.5), (1.1, 0.04, 0.3), (1.3, 0.1, 0), (1.9, 0.1, 0)]
        ]
        stop = harness.stop_feedback(rows, 1)
        self.assertAlmostEqual(stop["drift_m"], 0.1)
        self.assertAlmostEqual(stop["equivalent_s"], 0.2)
        self.assertIsNone(harness.stop_feedback(rows, 0))
        m = harness.Monitor()
        for i, h in enumerate((14, 18, 24, 32)):
            m.observe(
                1,
                i * 0.3,
                Pose(i * 0.15, 0, 0),
                0.5,
                None,
                (510, 590 + i * 45),
                height=h,
            )
        quick = m.approach_factor(0.95, 0)
        late = m.approach_factor(1.35, stop["equivalent_s"])
        self.assertLess(late, quick)
        self.assertGreater(late, 0)
        m.observe(1, 1.4, Pose(0.66, 0, 0), 0.5, None, None)
        self.assertEqual(m.approach_factor(1.5, 0.2), 1)

    def test_new_angle_is_not_a_recovery(self):
        import harness

        history = harness.RecoveryHistory()
        history.begin("a", Pose(0, 0, 0), "scan_right", 1, False)
        e = history.after("a", Pose(0, 0, -0.8), 2, False)
        self.assertFalse(e["productive"])
        history.begin("a", Pose(0, 0, -0.8), "scan_left", 3, False)
        self.assertTrue(history.after("a", Pose(0, 0, 0), 4, True)["productive"])

    def test_braking_chain_on_stable_images(self):
        import instance

        pic = self.f.pic
        box = instance.BoxFlow(pic, (50, 80, 90, 50))
        box.stamp = 1
        box.count = 12
        box.near = True
        self.assertFalse(box.bridge([(1.2, pic), (2.6, pic)], 2.7))
        self.assertEqual(box.stamp, 1)


class Memory(Field):
    def test_recent_binding(self):
        import planner

        goal = "前往上个任务找到的白门旁灭火器附近停下"
        self.assertEqual(planner.local_plan(goal), [dict(goal=goal, kind="revisit")])
        c = self.f.c
        for site, trip, node, label in [
            (c.site, "old", 202, "白门旁红色灭火器"),
            (c.site, "new", 207, "去往右前方白门旁红色灭火器跟前"),
            ("other", "else", 208, "白门旁灭火器"),
        ]:
            c.db.append_events(
                site,
                trip,
                [dict(kind="verified", goal=label, step=1, task_kind="go", node=node)],
            )
        self.assertEqual(c.db.store.recent(c.site, goal)["approach"], 207)
        self.assertEqual(
            c.db.store.recent(c.site, goal, exclude_run="new")["approach"], 202
        )
        self.assertIsNone(c.db.store.recent(c.site, "去上个任务找到的黑门旁灭火器附近"))
        self.assertIsNone(c.db.store.recent(c.site, "去灭火器"))
        self.assertIsNone(c.db.store.recent("absent", goal))
        self.assertIsNone(c.db.store.recent(c.site, goal, before="2000-01-01"))
        c.db.append_events(
            c.site,
            "new",
            [
                dict(
                    kind="verified",
                    goal="白门旁灭火器",
                    step=2,
                    task_kind="go",
                    node=209,
                )
            ],
        )
        self.assertIsNone(c.db.store.recent(c.site, goal))

    def test_prior_trip_reference_is_not_bound_by_current_visits(self):
        from planner import Journey

        j = Journey([dict(kind="revisit", goal="前往上次找到的灭火器附近停下")], 1)
        j.visits = [("灭火器", 12)]
        j.bind_revisits()
        self.assertIsNone(j.destination())
        j.saved[j.current["goal"]] = 24
        self.assertEqual(j.destination(), 24)

    def test_known_shortcut_when_home_bearing_is_unknown(self):
        from unittest.mock import Mock

        import test_home_navigation

        from trail import Guide, HomeGuide

        f = test_home_navigation.HomeNavigation()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        guide = Guide(list(reversed(r.trail.points)))
        near = Guide([guide.path[0], guide.path[-1]])
        r.grid = Mock()
        r.grid.home_bearing.return_value = "unknown"
        r.grid.uses_new_floor.return_value = False
        r.grid.supports_shortcut.return_value = True
        self.assertIsNone(r.home_candidate(guide, guide.path[0].pose, near, None))
        r.grid.supports_shortcut.return_value = False
        self.assertIsInstance(
            r.home_candidate(guide, guide.path[0].pose, near, None), HomeGuide
        )

    def test_path_identity(self):
        import route_grid
        from trail import Guide, Mark

        path = [Mark(1, Pose(0, 0, 0), 1), Mark(2, Pose(1, 0, 0), 2)]
        g = Guide(path)
        key = route_grid.path_id(g)
        self.assertEqual(key, route_grid.path_id(Guide(path)))
        self.assertNotEqual(key, route_grid.path_id(Guide(path[::-1])))
        self.assertNotEqual(key, route_grid.path_id(route_grid.GridGuide(path)))


class Costs(unittest.TestCase):
    def test_prepared_reason(self):
        import harness

        w = harness.Latest()
        self.addCleanup(w.close)
        p = Pose(0, 0, 0)
        a = w.reserve(("a",), 1, p)
        w.publish(a, dict(hint={"a": 1}))
        self.assertEqual(w.read(("a",), 2, p)[0], "ready")
        self.assertEqual(w.read(("b",), 2, p)[0], "revision_or_goal")
        self.assertEqual(w.read(("a",), 12, p)[0], "expired")
        self.assertIsNone(w.read(("a",), 2, Pose(2, 0, 0))[1])

    def test_only_identical_unresolved_view_is_reusable(self):
        import harness

        cache = harness.ObservationCache()
        for t in [1, 2]:
            cache.observe(1, t, {}, [b"frame"], lambda: dict(action="ambiguous"))
        self.assertTrue(cache.hit)
        cache.observe(1, 3, {}, [b"new"], lambda: dict(action="arrived"))
        cache.observe(1, 4, {}, [b"new"], lambda: dict(action="arrived"))
        self.assertFalse(cache.hit)

    def test_cloud_credit_belongs_to_same_step(self):
        from audit_v4 import metrics

        v = metrics(
            [
                dict(
                    kind="cloud",
                    step=0,
                    effort="high",
                    ms=11,
                    answer=dict(view_preference="scan_right"),
                ),
                dict(kind="replan", step=1, strategy="scan_right"),
                dict(
                    kind="cloud",
                    step=2,
                    effort="high",
                    ms=23,
                    answer=dict(view_preference="scan_left"),
                ),
                dict(kind="replan", step=2, strategy="scan_left"),
                dict(
                    kind="recovery_evidence",
                    step=2,
                    effect="reacquired",
                    strategy="scan_left",
                ),
            ]
        )
        self.assertEqual(v["high_ms"], 34)
        self.assertEqual(v["suggested_executed"], 1)
        self.assertEqual(v["suggested_reacquired"], 1)

    def test_costly_observation_outcomes(self):
        from audit_v4 import metrics

        def event(visible, effort="high", step=1):
            return dict(
                kind="cloud",
                step=step,
                tool="observe",
                effort=effort,
                ms=123,
                answer=dict(target_visible=visible, target_consistent=visible),
            )

        m = metrics(
            [event(False, "none"), event(True), event(True), event(True, step=2)]
        )
        self.assertEqual(m["high_positive_transition"], 1)
        self.assertEqual(m["high_repeated_positive"], 1)
        self.assertEqual(m["high_without_prior"], 1)

    def test_candidate_is_not_use_until_same_path_moves(self):
        from audit_v4 import metrics

        events = [
            dict(kind="grid_candidate", path_id="a"),
            dict(kind="grid_route", path_id="a"),
            dict(kind="route_applied", path_id="a"),
            dict(kind="request", path_id="a", speed=[0, 0, 0]),
            dict(kind="request", path_id="b", speed=[0.25, 0, 0]),
        ]
        self.assertEqual(metrics(events).get("grid_paths_commanded", 0), 0)
        self.assertEqual(
            metrics(
                events + [dict(kind="request", path_id="a", speed=[0.25, 0, 0])] * 2
            )["grid_paths_commanded"],
            1,
        )

    def test_detour_penalty(self):
        from experience import leg_penalty

        self.assertGreater(
            leg_penalty([dict(kind="progress_review", state="overshot")]), 0
        )
        self.assertEqual(leg_penalty([dict(kind="verified")]), 0)


class RoomWorkflow(Field):
    def test_stop_on_generic_threshold_then_confirm_fresh_still_exposure(self):
        import time

        r = self.r
        r.text = r.j.current["goal"] = "自主探索寻找一间会议室，走到其门口停下"
        r.executive.landmark.identity = None
        r.executive.landmark.photo = None
        r.executive.landmark.last_ray = None
        r.stops = 1
        r.c.use_world = False
        answer = dict(
            scene="门框内可见成排桌椅",
            match=0,
            target_visible=False,
            target_consistent=False,
            target_identity="房间入口，暂无会议室标识",
            proximity="distant",
            base_y=967,
            target_x=528,
            goal_en="meeting room entrance",
            target_box=[],
            evidence="入口清晰，标识不明",
            action="navigate",
            semantic=True,
            instruction="Look for a meeting room",
            aim_x=500,
        )
        with (
            patch.object(
                r, "frame", side_effect=lambda: (time.monotonic(), self.f.pic)
            ),
            patch.object(r, "ask", side_effect=[answer]) as model,
            patch("live.paired_pose", return_value=self.f.pose),
            patch.object(self.f.track, "view", return_value={"still": True}),
            patch.object(
                r, "segment", side_effect=AssertionError("walked through door")
            ),
            patch.object(r, "execute_turn", side_effect=AssertionError("pivot")),
        ):
            message = r.execute()
            self.assertTrue(r.j.done, message)
            self.assertEqual(model.call_count, 1)
