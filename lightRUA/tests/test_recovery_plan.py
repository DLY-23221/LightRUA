import math
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Mark, Pose


class Recovery(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = Run(c)
        c.worker = r
        r.j = Journey(
            [dict(kind="go", goal="展厅入口"), dict(kind="go", goal="服务台")], 1
        )
        r.j.index = 1
        r.executive.enter(1, r.j.current)
        r.trail.bind(0)
        r.trail.points = [Mark(1, Pose(0, 0, 0), 1), Mark(2, Pose(0.9, 0, 0), None)]
        self.pic = adapters.sample()
        self.x = 0.9
        self.yaw = 0
        self.t = 0
        self.actions = []
        self.distance = 0.8
        self.frame()

    def frame(self):
        self.t += 0.05
        self.c.feedback.track.rows.append(dict(t=self.t, x=self.x, y=0, yaw=self.yaw))
        return self.t, self.pic

    def ask(self, tool, ctx, images):
        self.fail("Local recovery unexpectedly called the cloud: " + tool)

    def turn(self, angle):
        self.assertLessEqual(abs(angle), 90)
        self.actions.append("turn")
        self.yaw += math.radians(angle)
        self.frame()
        return True

    def segment(self, task, instruction):
        self.assertEqual(task, "vlnce")
        self.assertAlmostEqual(abs(self.yaw), math.pi, delta=0.05)
        self.assertNotIn("backward", instruction)
        self.actions.append("advance")
        self.x -= self.distance
        self.frame()

    def run_recovery(self, reason="前方受阻"):
        r = self.r
        with (
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "ask", side_effect=self.ask),
            patch.object(r, "segment", side_effect=self.segment),
            patch.object(r, "execute_turn", side_effect=self.turn),
        ):
            return r.replan(
                dict(action="blocked", evidence="前方贴近遮挡"),
                self.t,
                self.pic,
                reason,
            )

    def test_retreat_rechecks_each_action_preserves_goal(self):
        self.assertTrue(self.run_recovery())
        self.assertEqual(self.actions, ["turn", "turn", "advance", "turn", "turn"])
        self.assertAlmostEqual(math.remainder(self.yaw, math.tau), 0, delta=0.05)
        self.assertEqual(self.r.j.index, 1)
        self.assertEqual(self.r.j.current["goal"], "服务台")
        self.assertIsNone(self.r.j.confirmed)
        self.assertIsNone(self.r.trail.active)
        self.assertIn("replan_result", [e["kind"] for e in self.r.pending])

    def test_no_travel_record_no_blind_retreat(self):
        self.r.trail.points = self.r.trail.points[-1:]
        self.run_recovery()
        self.assertEqual(self.actions, ["turn"])

    def test_failed_scan_replans_once_from_measured_pose_without_parent_restart(self):
        r = self.r
        angles = []

        def attempt(angle):
            angles.append(angle)
            return False if len(angles) == 1 else self.turn(angle)

        with (
            patch.object(type(r), "clock", unittest.mock.Mock(monotonic=lambda: self.t)),
            patch.object(r, "ask", side_effect=self.ask),
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "execute_turn", side_effect=attempt),
        ):
            self.assertTrue(
                r.recover_plan({"action": "help"}, self.t, self.pic, "找目标")
            )
        self.assertEqual(angles, [35, -35])
        self.assertAlmostEqual(self.yaw, math.radians(-35))
        self.assertEqual(r.j.index, 1)
        self.assertIsNone(r.j.confirmed)
        self.assertEqual([v["success"] for _, v in r.outcomes], [False, True])

    def test_no_progress_abandons_remaining_plan(self):
        self.distance = 0
        self.run_recovery()
        self.assertEqual(self.actions[-1], "advance")
        self.assertEqual(self.r.j.index, 1)

    def test_scan_replaces_retreat_and_requires_new_observation(self):
        with patch.object(self.r, "map_hint", return_value={"bearing_deg": -40}):
            self.assertTrue(self.run_recovery("找目标"))
        self.assertLess(self.yaw, 0)
        self.assertEqual(self.actions, ["turn"])

    def test_multi_view_bearing_aims_scan_and_failed_side_is_not_repeated(self):
        hint = dict(xy=[2, -2], inliers=3, source="local", bearing_deg=-52)
        angles = []

        def turn(angle):
            angles.append(angle)
            return False if len(angles) == 1 else self.turn(angle)

        with (
            patch.object(type(self.r), "clock", unittest.mock.Mock(monotonic=lambda: self.t)),
            patch.object(self.r, "frame", side_effect=self.frame),
            patch.object(self.r, "map_hint", return_value=hint),
            patch.object(self.r, "execute_turn", side_effect=turn),
        ):
            self.assertTrue(
                self.r.recover_plan({"action": "help"}, self.t, self.pic, "找目标")
            )
        self.assertEqual(angles, [-52, 35])
        self.assertEqual(self.r.j.index, 1)

    def test_disputed_edge_precedes_old_bearing_and_uses_current_yaw(self):
        r = self.r
        r.replans = [(1, Pose(0.9, 0, math.radians(35)), "scan_right")]
        with (
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "execute_turn", side_effect=self.turn),
            patch.object(r, "map_hint", return_value={"bearing_deg": -60}),
            patch.object(
                r, "segment", side_effect=AssertionError("unverified approach")
            ),
        ):
            self.assertTrue(
                r.replan(
                    dict(action="ambiguous", arrival_edge="scan_left"),
                    self.t,
                    self.pic,
                    "边缘",
                )
            )
        self.assertAlmostEqual(math.degrees(self.yaw), 35, delta=1)
        self.assertEqual(r.j.index, 1)
        self.assertEqual(self.actions, ["turn"])

    def test_preview_or_lost_odometry_cannot_recover(self):
        self.c.authorized = False
        self.assertFalse(self.run_recovery())
        self.c.authorized = True
        self.r.trail.generation = 20
        self.assertFalse(self.run_recovery())
        self.assertFalse(self.actions)

    def test_waits_for_next_exposure_after_settling(self):
        r = self.r
        with patch.object(
            r, "frame", side_effect=[(1, self.pic), (1, self.pic), (1.2, self.pic)]
        ):
            self.assertEqual(r.frame_after(1)[0], 1.2)

    def test_cancel_during_pivot_check_prevents_motion(self):
        r = self.r

        def cancel():
            result = self.frame()
            self.c.active = False
            return result

        with (
            patch.object(r, "frame", side_effect=cancel),
            patch.object(r, "ask", side_effect=self.ask),
            patch.object(r, "execute_turn") as turn,
            patch.object(r, "segment") as move,
        ):
            with self.assertRaises(InterruptedError):
                r.replan(dict(action="blocked"), self.t, self.pic, "遮挡")
            turn.assert_not_called()
            move.assert_not_called()

    def test_history_stays_in_episode_without_persisting_every_intermediate_jpeg(self):
        r = self.r
        r.watch_visual = True
        r.sample_image(1, self.pic, "vlnce", history=True)
        r.sample_image(2, self.pic, "vlnce")
        self.assertEqual([t for t, _ in r.leg_frames], [1, 2])
        self.assertEqual([row[2] for row in r.pending_rgb], [2])
        r.archive_history = True
        r.sample_image(3, self.pic, "vlnce", history=True)
        self.assertEqual([row[2] for row in r.pending_rgb], [2, 3])

    def test_cloud_has_no_recovery_or_path_voting_tools(self):
        from planner import RULES, SCHEMAS

        for name in ("replan", "inspect_step", "inspect_pivot"):
            self.assertNotIn(name, SCHEMAS)
            self.assertNotIn(name, RULES)

    def test_blocked_in_execute_inserts_recovery_then_reobserves_original_goal(self):
        r = self.r
        calls = []

        class SecondObservation(Exception):
            pass

        def observe(dest, recheck=None):
            calls.append((r.j.current["goal"], recheck))
            if len(calls) > 1:
                raise SecondObservation
            stamp, jpeg = self.frame()
            return dict(action="blocked", match=0, evidence="遮挡"), stamp, jpeg

        with (
            patch.object(r, "observe", side_effect=observe),
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "ask", side_effect=self.ask),
            patch.object(r, "segment", side_effect=self.segment),
            patch.object(r, "execute_turn", side_effect=self.turn),
        ):
            with self.assertRaises(SecondObservation):
                r.execute()
        self.assertEqual([g for g, _ in calls], ["服务台", "服务台"])
        self.assertIn("退至来路观察位", calls[-1][1])
        self.assertEqual(self.actions.count("advance"), 1)
        self.assertEqual(self.r.telemetry.index, 1)

    def test_explore_dead_end_without_a_fork_can_change_view(self):
        r = self.r
        r.executive.mode = "Explore"
        r.executive.previous = Pose(0.9, 0, 0)

        class AfterTurn(Exception):
            pass

        def observe(*args):
            if self.yaw:
                raise AfterTurn
            stamp, jpeg = self.frame()
            return dict(action="blocked", match=0, evidence="无分支"), stamp, jpeg

        with (
            patch.object(r, "observe", side_effect=observe),
            patch.object(r, "frame", side_effect=self.frame),
            patch.object(r, "ask", side_effect=self.ask),
            patch.object(r, "execute_turn", side_effect=self.turn),
            patch.object(r, "wait_for_scene", return_value=None),
        ):
            with self.assertRaises(AfterTurn):
                r.execute()
        self.assertGreater(self.yaw, 0)
        self.assertEqual(self.r.j.index, 1)


class ActiveFallback(unittest.TestCase):
    def test_unchanged_view_moves_to_new_sector_then_yields(self):
        f = Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        f.c.motor = object()
        self.addCleanup(setattr, f.c, "motor", None)
        with (
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(r, "execute_turn", side_effect=f.turn),
            patch.object(r, "await_stop"),
            patch.object(r, "ask", side_effect=f.ask),
            patch.object(f.c.feedback.track, "view", return_value={"still": True}),
        ):
            self.assertTrue(r.wait_for_scene(f.pic, "遮挡"))
            self.assertEqual(f.actions, ["turn"])
            for _ in range(3):
                if not r.wait_for_scene(f.pic, "遮挡"):
                    break
            self.assertTrue(f.c.paused)
            saved = f.c.paused_run.mission
            self.assertIsNot(saved.j, r.j)
            self.assertEqual(saved.trail.id, r.trail.id)
            self.assertEqual(saved.j.current, r.j.current)
            self.assertEqual(saved.j.index, r.j.index)
            self.assertLessEqual(len(f.actions), 2)
