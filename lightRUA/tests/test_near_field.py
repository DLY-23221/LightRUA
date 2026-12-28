import json
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import test_recovery_plan
from live import MissionDeferred
from near_field import assess, Reading, Monitor
from trail import Pose


def scene():
    return np.broadcast_to(np.linspace(0.2, 1, 140)[:, None], (140, 252)).copy()


class Depth(unittest.TestCase):
    def test_floor_and_chassis(self):
        d = scene()
        d[:, 182:] = 1
        self.assertEqual(assess(d).level, "open")
        d[:, 80:170] = 1
        self.assertEqual(assess(d).level, "stop")

    def test_thin_post_and_asymmetric_risk(self):
        d = scene()
        d[:, 120:140] = 1
        self.assertEqual(assess(d).level, "stop")
        d = scene()
        d[:, 50:90] = 1
        self.assertEqual(assess(d).level, "slow")
        self.assertEqual(assess(d).side, "left")
        d[0, 0] = np.nan
        with self.assertRaises(ValueError):
            assess(d)

    def test_freshness_is_based_on_exposure(self):
        m = Monitor()
        self.assertEqual(m.read(10).level, "unavailable")
        m.publish(10, assess(scene()))
        self.assertEqual(m.read(10.1).level, "open")
        self.assertEqual(m.read(10.5).level, "stale")
        self.assertEqual(m.read(9.9).level, "stale")


class Control(unittest.TestCase):
    def setUp(self):
        f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f = f
        self.c, self.r = f.c, f.r
        self.c.owner = "tab"
        self.motor = self.c.motor = Mock(ready=True, moving=False)
        self.c.camera.proximity = Monitor()
        self.c.last_beat = self.now = time.monotonic()
        self.c.feedback.sending = Mock()

    def tearDown(self):
        self.c.motor = None

    def test_blocked_before_start_does_not_dispatch_model_command(self):
        with self.assertRaises(MissionDeferred):
            self.r.emit([0.4, 0, 0], self.now)
        self.assertFalse(any(self.motor.send.call_args.args[0]))
        self.assertEqual(self.r.j.index, 1)

    def test_brake_during_model_wait_even_without_plan(self):
        monitor = self.c.camera.proximity
        monitor.publish(self.now, assess(scene()))
        self.r.emit([0.4, 0, 0], self.now)
        self.assertGreater(self.motor.send.call_args.args[0][0], 0)
        self.motor.moving = True
        self.assertIsNone(self.r.plan)
        monitor.publish(self.now + 0.05, Reading("stop"))
        self.r.control_tick(self.now + 0.06)
        self.assertFalse(any(self.motor.send.call_args.args[0]))
        monitor.publish(self.now + 0.1, assess(scene()))
        with self.assertRaises(MissionDeferred):
            self.r.check()

    def test_soft_risk_scales_twist_and_bounds_expiry(self):
        self.c.camera.proximity.publish(self.now, Reading("slow", "right"))
        self.r.emit([0.4, 0.02, 0.2], self.now)
        speed, end = self.motor.send.call_args.args
        self.assertLess(speed[0], 0.4)
        self.assertAlmostEqual(speed[2] / speed[0], 0.5)
        self.assertLess(end, self.now + 0.4)

    def add(self, trip, y, label="去往右前方红色灭火器跟前"):
        db = self.c.db.db
        db.execute(
            "INSERT INTO map_registration VALUES (?,?,?,?,?,?,?)",
            (
                self.r.site,
                self.r.trail.id,
                trip,
                0,
                y,
                0,
                json.dumps([[[0, 0], [0, 0]]] * 3),
            ),
        )
        db.execute(
            "INSERT INTO object_visits VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (self.r.site, trip, 0, trip, label, None, None, None, "[5,0]", 1, ""),
        )

    def test_multi_trip_cue_can_choose_a_scan_but_cannot_complete(self):
        f = self.f
        goal = "前往白门旁的红色灭火器"
        self.r.j.current["goal"] = goal
        self.r.executive.ambiguous_cues.add(1)
        self.add("a", -1)
        self.add("b", -1.6)
        with (
            patch.object(self.r, "execute_turn", side_effect=f.turn),
            patch.object(self.r, "frame", side_effect=f.frame),
        ):
            self.assertTrue(
                self.r.replan(
                    dict(action="ambiguous", scan_x=728), f.t, f.pic, "目标消歧"
                )
            )
        self.assertLess(f.yaw, 0)
        self.assertEqual(f.actions, ["turn"])
        self.assertIsNone(self.r.j.confirmed)
        self.assertEqual(self.r.j.index, 1)

    def test_cross_run_ambiguity_and_other_qualifiers(self):
        def hint():
            return self.c.db.store.registered_direction(
                self.r.site, self.r.trail.id, "前往白门旁的红色灭火器", Pose(0, 0, 0)
            )

        self.add("a", -1)
        self.add("b", -1, "去木柱旁的红色灭火器")
        self.assertIsNone(hint())
        self.add("c", 1.8)
        self.assertIsNone(hint())


class RecoveryTests(unittest.TestCase):
    def test_opening_is_an_inspection_not_arrival_on_progress_stop(self):
        import intent

        obs = dict(
            scene="左侧为黑框磨砂玻璃门及白色墙面",
            evidence="左侧近处有黑框磨砂玻璃门洞，门槛已接近，但看不清室内",
            entry_side="outside",
            room_evidence="unknown",
            target_visible=False,
            target_x=230,
            base_y=400,
        )
        self.assertTrue(intent.inspect_opening("找一间会议室到门口", obs))
        self.assertFalse(
            intent.inspect_opening(
                "找一间会议室到门口", dict(obs, evidence="远处有门洞")
            )
        )
        self.assertFalse(intent.inspect_opening("进入会议室", obs))
        self.assertFalse(
            intent.inspect_opening(
                "找一间会议室到门口", dict(obs, room_evidence="contradicted")
            )
        )

    def test_scan_only_heading_constrains_blind_search(self):
        import harness

        w = harness.SearchProgress()
        for i in range(6):
            flagged = w.update(i * 0.4, Pose(0, 0.2 * i, 1.6), False, axis=0.0)
        self.assertTrue(flagged)
        self.assertEqual(w.evidence["reason"], "leaving_bearing")
        self.assertFalse(w.update(2.4, Pose(0, 1.2, 1.6), True, axis=0.0))

    def test_oblique_adjustment_requires_support_from_arc_and_front(self):
        import near_field as nf

        d = scene()
        d[:, 50:90] = 1
        r = assess(d)
        speed = [0.45, 0.0, 0.0]
        right = [(i * 0.15, -i * 0.035, -0.1) for i in range(1, 11)]
        left = [(x, -y, -a) for x, y, a in right]
        self.assertLess(nf.caution(speed, r, right)[1], 0)
        self.assertEqual(nf.caution(speed, r, left)[1], 0)
        self.assertEqual(nf.caution(speed, r, None)[1], 0)
        self.assertEqual(nf.caution([0, 0, 0.5], r, right)[:2], [0, 0])
        self.assertEqual(nf.caution([0, 0, 0], r, right), [0, 0, 0])
        d = scene()
        d[:, 150:180] = 1
        self.assertGreater(nf.caution(speed, assess(d), left)[1], 0)


class Corridor(unittest.TestCase):
    def test_only_continuous_supported_floor_is_an_observation_option(self):
        from dense_nav import Survey
        from atlas import Transform

        s = Survey.__new__(Survey)
        s.origin = np.array([-2.0, -2.0])
        s.floor = np.ones((50, 50), np.uint8)
        s.block = np.zeros_like(s.floor)
        s.block[19:22, 28:] = 1
        s.floor[12:18, 25:] = 0
        p = Pose(0, 0, 0)
        self.assertEqual(s.sectors(Transform(), p), ("blocked", "floor", "unknown"))
        self.assertEqual(s.sectors(Transform(x=10), p), ("unknown",) * 3)

    def test_frame_buffer_is_bounded_and_scoped(self):
        import site_scan

        s = site_scan.SiteScan.__new__(site_scan.SiteScan)
        s.closed = False
        s.originals = {}
        for i in range(8):
            s.retain(site_scan.SITE, "run", i, b"jpeg")
        s.retain("other", "run", 8, b"bad")
        self.assertEqual(list(s.originals), [("run", i) for i in range(2, 8)])


class Flank(unittest.TestCase):
    def test_only_a_conflicting_bend_with_a_supported_view(self):
        import near_field as nf

        d = scene()
        d[:, 50:90] = 1
        signal = assess(d)
        model = dict(
            visible=False,
            waypoints=[(0.2, 0.04, 0.12), (0.7, 0.25, 0.4), (1, 0.5, 0.44)],
        )
        self.assertEqual(nf.flank_view(signal, [0.35, 0, 0.31], model), -20)
        self.assertIsNone(nf.flank_view(signal, [0.35, 0, -0.2], model))
        self.assertIsNone(
            nf.flank_view(signal, [0.35, 0, 0.31], dict(model, visible=True))
        )
        self.assertIsNone(nf.flank_view(Reading("stop"), [0.35, 0, 0.31], model))
        d[:, 130:180] = 1
        self.assertIsNone(nf.flank_view(assess(d), [0.35, 0, 0.31], model))

    def test_real_dispatch_respects_map_veto(self):
        c = Control()
        c.setUp()
        self.addCleanup(c.doCleanups)
        self.addCleanup(c.tearDown)
        r = c.r
        r.watch_visual = True
        d = scene()
        d[:, 50:90] = 1
        c.c.camera.proximity.publish(c.now, assess(d))
        path = [(i * 0.15, -i * 0.035, -0.1) for i in range(1, 11)]
        with patch.object(c.c, "scan") as scan:
            scan.sectors.return_value = ("floor", "blocked", "floor")
            v = r.emit([0.4, 0, 0], c.now, path=path)
            self.assertLess(v[1], 0)
            scan.sectors.return_value = ("floor", "blocked", "unknown")
            v = r.emit([0.4, 0, 0], c.now, path=path)
            self.assertEqual(v[1], 0)

    def test_yield_then_fresh_view_then_one_scan(self):
        c = Control()
        c.setUp()
        self.addCleanup(c.doCleanups)
        self.addCleanup(c.tearDown)
        r = c.r
        r.watch_visual = True
        d = scene()
        d[:, 50:90] = 1
        m = c.c.camera.proximity
        model = dict(
            visible=False,
            waypoints=[(0.2, 0.04, 0.12), (0.7, 0.25, 0.4), (1, 0.5, 0.44)],
        )
        m.publish(c.now - 0.1, assess(d))
        self.assertTrue(r.yield_flank([0.4, 0, 0.3], model))
        self.assertFalse(any(c.motor.send.call_args.args[0]))
        with (
            patch.object(r.tools, "call") as tool,
            patch.object(r, "frame", return_value=(c.now, b"fresh")),
            patch.object(c.c.feedback.track, "view", return_value={"still": True}),
        ):
            r.inspect_flank()
            tool.assert_not_called()
            m.publish(c.now, assess(d))
            r.inspect_flank()
            tool.assert_not_called()
            c.c.feedback.track.rows[-1]["t"] = c.now
            r.inspect_flank()
            tool.assert_called_once_with("turn_relative", -20)
            self.assertEqual(r.reference, b"fresh")
            self.assertIsNotNone(r.hint_pose)
            with self.assertRaises(MissionDeferred):
                r.yield_flank([0.4, 0, 0.3], model)
