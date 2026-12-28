"""No hardware. Exercise the installed Open-RUA executor and real behavior tree."""

import unittest
from unittest.mock import MagicMock, patch
from rua_runtime import MissionTools
from skill_tree import SkillTree
from harness import Handoff


class Receipts(unittest.TestCase):
    def setUp(self):
        self.r = r = MagicMock()
        r.c.motor.moving = False
        r.c.feedback.expected_stop = None
        r.frame.return_value = (7, b"a")
        r.frame_after.return_value = (8, b"b")
        self.tools = t = MissionTools(r)
        self.addCleanup(t.close)
        self.tree = s = SkillTree()
        self.addCleanup(s.close)

    def test_partial_flank_is_not_success_but_allows_one_fresh_replan(self):
        self.r.segment.return_value = "flank_review"
        self.tree.choose(0)
        self.assertEqual(
            "flank_review",
            self.tree.execute(0, lambda skill: self.tools.call(skill, "approach")),
        )
        self.assertEqual("FAILURE", self.tree.dispatch.status.name)
        self.r.await_stop.assert_called_once()
        self.r.frame_after.assert_called_once_with(7)
        self.assertEqual((8, b"b"), self.tools.take_snapshot())
        self.assertIsNone(self.tools.take_snapshot())
        self.r.segment.assert_called_once()

    def test_failed_refresh_requires_actual_executor_ack(self):
        self.r.segment.return_value = "recheck_course"
        original = self.tools.executor.call

        def broken(name, data):
            result = original(name, data)
            if name == "refresh_pose":
                result.output.extra["replan"]["snapshot_id"] = "7"
            return result

        with patch.object(self.tools.executor, "call", side_effect=broken):
            with self.assertRaisesRegex(RuntimeError, "回执"):
                self.tools.call("explore", "door")
        self.r.segment.assert_called_once()

    def test_declined_turn_or_view_never_reports_success(self):
        self.r.execute_turn.return_value = None
        self.r.move_to_view.return_value = False
        self.assertIsNone(self.tools.call("turn_relative", 15))
        self.assertFalse(self.tools.call("move_to_view"))
        self.r.frame_after.assert_not_called()
        self.assertEqual(
            len(
                [
                    1
                    for x in self.r.record.call_args_list
                    if x.args[0] == "rua_tool" and x.kwargs.get("success") is False
                ]
            ),
            2,
        )


class ClosedLoop(unittest.TestCase):
    def setUp(self):
        self.h = h = Handoff()
        self.token = h.bind("run", 1, 0, 0, "go", "door", None, None)
        self.report = h.end(
            self.token,
            False,
            False,
            {},
            "search_detour",
            3,
            [],
            stamp=9,
            plan=["explore", "observe_scene", "navigate"],
        )
        self.seen = dict(target_consistent=True, target_visible=True, action="navigate")

    def test_plan_requires_new_evidence_for_same_goal(self):
        h = self.h
        self.assertIsNone(h.resolve(self.token, 8, self.seen))
        d = h.resolve(self.token, 10, self.seen)
        self.assertEqual(d["next_skill"], "navigate")
        self.assertEqual(d["status"], "candidate_seen")
        self.assertEqual(self.report["status"], "needs_observation")
        self.assertIsNone(h.resolve(self.token, 11, self.seen))
        self.assertEqual(h.commit(self.token, 8)["status"], "verified")
        self.assertIsNone(h.commit(self.token, 8))

    def test_rejected_or_hidden_does_not_consume_approach(self):
        h = self.h
        d = h.resolve(self.token, 10, self.seen, conflict=True)
        self.assertEqual(d["status"], "conflict")
        self.assertIsNone(d["next_skill"])
        h.bind("run", 1, 0, 1, "go", "door", None, None)
        self.assertIsNone(h.resolve(self.token, 11, self.seen))
        self.assertIsNone(h.commit(self.token, 8))


class Search(unittest.TestCase):
    def setUp(self):
        import test_recovery_plan

        self.f = f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = r = f.r
        r.executive.mode = "Explore"
        self.angles = []

    def scan(self, **evidence):
        f, r = self.f, self.r

        def turn(a):
            self.angles.append(a)
            return f.turn(a)

        with (
            patch.object(r, "execute_turn", side_effect=turn),
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(
                r, "segment", side_effect=AssertionError("scan authorized translation")
            ),
        ):
            r.replan(
                dict(action="ambiguous", target_visible=False, **evidence),
                f.t,
                f.pic,
                "定位",
            )
        self.assertEqual(r.j.index, 1)
        self.assertFalse(r.j.confirmed)

    def test_current_opening_used_before_default_scan(self):
        self.scan(branches=[500, 697])
        self.assertEqual(self.angles, [-20])

    def test_weak_pixel_can_only_select_a_view(self):
        self.scan(scan_x=728)
        self.assertEqual(self.angles, [-23])
        self.assertIsNone(self.r.scan_axis)
        self.assertEqual(self.r.bound_objects, {})

    def test_different_registered_instances_use_pixel_to_select_view(self):
        cues = [
            dict(source="registered_view", observations=2, bearing_deg=a, exact=True)
            for a in [29, -14]
        ]
        with patch.object(self.r.c.db.store, "view_candidates", return_value=cues):
            self.scan(scan_x=728)
        self.assertEqual(self.angles, [-18])
        self.assertEqual(self.r.bound_objects, {})

    def test_repeated_scan_misses_break_left_bias_across_poses(self):
        from trail import Pose

        h = self.r.recovery_history
        key = (1, 0, self.r.j.current["goal"])
        for i in (1, 2):
            h.begin(key, Pose(4 * i, 1, 0), "scan_left", 3 * i, False)
            h.after(key, Pose(4 * i, 1, 0.6), 3 * i + 1, False)
        self.scan()
        self.assertEqual(self.angles, [-35])

    def test_no_repeated_forced_scan_of_rejected_opening(self):
        from trail import Pose

        h = self.r.recovery_history
        key = (1, 0, self.r.j.current["goal"])
        h.seen(key, Pose(0.9, 0, -0.44))
        self.scan(branches=[755])
        self.assertGreater(self.angles[0], 0)

    def test_failed_view_in_recovery_is_not_truthy(self):
        from recovery_plan import Recovery, retreat_edge
        from trail import Pose

        p = Pose(0.9, 0, 0)
        rec = Recovery(self.r, 0, p, "goal")
        with (
            patch.object(rec, "face", return_value=True),
            patch.object(self.r, "frame", side_effect=self.f.frame),
            patch.object(self.r, "move_to_view", return_value="flank_review"),
            patch.object(
                self.r,
                "await_stop",
                side_effect=AssertionError("continued after partial"),
            ),
        ):
            self.assertFalse(
                rec.perform("retreat", retreat_edge(self.r.trail.points, p))
            )


class Policy(unittest.TestCase):
    def setUp(self):
        import test_recovery_plan
        from trail import Mark, Pose

        self.f = f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = r = f.r
        r.telemetry.index = r.j.index
        r.bind_step()
        r.executive.mode = "Explore"
        r.trail.points = [Mark(i, Pose(i - 1, 0, 0), i) for i in (1, 2, 3)]
        self.p = r.trail.points[-1].pose
        r.executive.previous = self.p
        self.book = b = r.executive.branches
        b.observe(r.trail.points[0], [500, 765])
        b.advance(self.p)
        self.obs = dict(semantic=True, action="navigate", target_visible=False)
        self.assertEqual(b.remaining, 1)

    def test_rejoin_resumes_remaining_branch_without_consuming_it_on_look(self):
        from trail import Pose

        r, b = self.r, self.book
        b.returning = origin = r.trail.points[0]
        r.trail.generation = 0
        # No second fork observation occurs between returning and departing.
        self.assertIsNone(b.resume_angle(origin.pose))
        b.rejoin([origin])
        with (
            patch.object(r, "look_direction", return_value=None),
            patch.object(r, "registered_view", return_value=None),
        ):
            turn = r.observation_turn(origin.pose, 0, self.obs)
            self.assertAlmostEqual(turn[0], -26.5)
            self.assertEqual(turn[1], "fork_view")
            # Backtracking often leaves the remainder behind the camera.
            behind = r.observation_turn(Pose(0, 0, 3.14), 0, self.obs)
            self.assertEqual(behind, (60, "fork_view", 0))
            for change in (
                dict(target_visible=True),
                dict(arrival_edge=True),
                dict(action="blocked"),
                dict(branches=[230]),
            ):
                self.assertIsNone(
                    r.observation_turn(origin.pose, 0, dict(self.obs, **change))
                )
            self.assertIsNone(r.observation_turn(origin.pose, 1, self.obs))
            self.assertIsNone(r.observation_turn(self.p, 0, self.obs))
        b.advance(Pose(0, 0, -0.46))
        self.assertEqual(b.remaining, 1)
        b.advance(Pose(1, -0.5, -0.46))
        self.assertEqual(b.remaining, 0)
        self.assertIsNone(b.fallback([origin], self.p))
        self.assertIsNone(b.resume_angle(origin.pose))

    def choose(self, names, **obs):
        from recovery_plan import choose_recovery

        self.r.j.previous_place = 1
        self.r.replans = [(1, self.p, n) for n in names]
        key = 1, 0, self.r.j.current["goal"]
        return choose_recovery(self.r, obs, self.f.t, self.p, key, "未找到目标")

    def test_third_pivot_uses_final_feedback_not_attempt_count(self):
        import math
        from recovery_plan import Recovery
        from trail import Pose

        r, f = self.r, self.f
        rec = Recovery(r, 0, self.p, "观察")
        with (
            patch.object(r, "await_stop"),
            patch.object(r, "execute_turn", return_value=True) as pivot,
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(
                rec,
                "current",
                side_effect=lambda: Pose(2, 0, math.radians(20 * pivot.call_count)),
            ),
        ):
            self.assertTrue(rec.face(math.radians(60)))
            self.assertEqual(pivot.call_count, 3)

    def test_repeat_attempts_do_not_hide_an_unexamined_skill(self):
        chosen = self.choose(["scan_left", "scan_left", "retreat"])
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.strategy, "scan_right")

    def test_near_object_edge_cannot_trigger_restart(self):
        chosen = self.choose(
            ["scan_right", "scan_left", "retreat"], arrival_edge="scan_right"
        )
        self.assertIsNone(chosen)

    def test_break_in_leg_rejected_before_any_retrace(self):
        self.r.trail.points.pop(1)
        self.assertIsNone(self.choose(["scan_left", "scan_right", "retreat"]))

    def test_repeated_unproductive_search_reopens_fork_not_blind_drive(self):
        r = self.r
        for i in range(2):
            r.handoff.end(
                r.handoff.active,
                False,
                False,
                {},
                "search_detour",
                3.2,
                [],
                stamp=i,
                plan=["explore", "observe_scene", "navigate"],
            )
            resolution = r.handoff.resolve(r.handoff.active, i + 0.25, self.obs)
            self.assertEqual(i + 1, resolution["missed_sectors"])
            with (
                patch.object(r, "frame", side_effect=self.f.frame),
                patch.object(r, "remember"),
                patch.object(
                    r, "segment", side_effect=AssertionError("unexpected movement")
                ),
            ):
                self.assertEqual(bool(i), r.recover_fork(self.obs, resolution))
        self.assertEqual(self.book.returning.node, 1)
        self.assertEqual([m.node for m in r.trail.active.path], [3, 2, 1])
        self.assertEqual(r.j.index, 1)
        self.assertFalse(r.j.confirmed)

    def test_never_send_through_blocked_link_or_at_target(self):
        d = dict(missed_sectors=2, status="searching")
        self.assertFalse(self.r.recover_fork(dict(self.obs, target_visible=True), d))
        with (
            patch.object(self.r.c.db.spatial, "closed", return_value=True),
            patch.object(self.r, "remember"),
            patch.object(self.r, "frame", side_effect=self.f.frame),
        ):
            self.assertFalse(self.r.recover_fork(self.obs, d))
        self.assertIsNone(self.book.returning)

    def test_conflicting_memory_detaches_id_and_forbids_automatic_swap(self):
        r = self.r
        with patch(
            "live.harness.lookup",
            side_effect=[{"object_id": "a"}, {"object_id": "b"}, {"object_id": "b"}],
        ):
            self.assertEqual("a", r.map_hint(self.p, 0)["object_id"])
            self.assertIsNone(r.map_hint(self.p, 0))
            self.assertFalse(r.bound_objects)
            self.assertNotIn("memory_id", r.diagnostics)
            self.assertIsNone(r.map_hint(self.p, 0))
        self.assertFalse(r.bound_objects)


class MemoryLook(unittest.TestCase):
    def setUp(self):
        import test_recovery_plan

        self.f = f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)

    def look(self, votes, success):
        f = self.f
        r = f.r
        with (
            patch.object(r, "look_direction", return_value=None),
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(r, "execute_turn", return_value=success),
            patch.object(
                r.c.db.store,
                "view_candidates",
                return_value=[
                    dict(observations=votes, source="registered_view", bearing_deg=19)
                ],
            ),
        ):
            return r.look_from_memory({}, f.t, f.pic)

    def test_denied_look_cannot_affect_next_motion(self):
        self.assertIn("未执行", self.look(2, None))
        self.assertFalse(self.f.r.executive.look_attempts)
        self.assertIsNone(self.f.r.scan_axis)
        self.assertFalse(
            any(
                e["kind"] == "registered_view" and e["state"] == "used"
                for e in self.f.r.pending
            )
        )

    def test_single_observation_is_not_axis(self):
        self.assertTrue(self.look(1, True))
        self.assertIsNone(self.f.r.scan_axis)
        self.assertEqual(self.f.r.executive.look_attempts, 1)

    def test_multi_trip_agreement_only_on_execution(self):
        self.assertTrue(self.look(2, True))
        self.assertIsNotNone(self.f.r.scan_axis)


class Loop(unittest.TestCase):
    def test_actual_tree_resumes_approach_only_after_observation(self):
        import test_dec26
        import time
        from test_goal_grounding import candidate

        f = test_dec26.Integration()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.f.r
        r.executive.mode = "Explore"
        r.stops = 0
        seq = []

        def observe(*args, **kw):
            seq.append("observe")
            visible = len(seq) > 1
            return (
                candidate(
                    target_visible=visible,
                    target_consistent=visible,
                    proximity="distant" if visible else "absent",
                    target_x=500,
                    aim_x=500,
                    base_y=0,
                    target_box=[],
                    instruction="Find the entrance.",
                ),
                time.monotonic(),
                f.f.pic,
            )

        def segment(*args):
            plan = r.tree.executing
            seq.append(plan[0])
            if len(seq) > 2:
                raise InterruptedError("done")
            report = r.handoff.end(
                r.handoff.active,
                False,
                False,
                {"rejected": []},
                "uncertain",
                1,
                [],
                stamp=time.monotonic(),
                plan=plan,
            )
            r.record("execution_report", **report)

        with (
            patch.object(r, "observe", side_effect=observe),
            patch.object(r, "segment", side_effect=segment),
            patch.object(r, "recover_view", return_value=False),
            patch.object(r, "prepare_approach"),
            patch.object(r, "await_stop"),
            self.assertRaisesRegex(InterruptedError, "done"),
        ):
            r.execute()
        self.assertEqual(seq, ["observe", "explore", "observe", "navigate"])
        self.assertEqual(len([e for e in r.pending if e["kind"] == "plan_resumed"]), 1)
        self.assertFalse(r.j.done)


class BranchIdentity(unittest.TestCase):
    def setUp(self):
        import test_recovery_plan

        self.f = f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = r = f.r
        self.c = c = f.c
        self.node = r.here = c.db.save(r.site, "起点", f.pic)
        r.trail.points.clear()
        from trail import Pose

        r.trail.capture(c.db, r.site, Pose(0, 0, 0), f.pic, "start", self.node)

    def branch(self, x):
        from trail import Pose

        r, f = self.r, self.f
        r.sent = False
        f.x = x
        r.waiting_fork = (r.here, Pose(x, 0, 0), [500, 810])
        r.save_fork(*f.frame())
        return r.trail.points[-1].node

    def test_stationary_recovery_cannot_move_old_place(self):
        first = self.branch(3)
        self.assertNotEqual(first, self.node)
        self.assertEqual(first, self.branch(3.15))
        self.assertNotEqual(first, self.branch(6))
        self.assertEqual(len(self.r.executive.branches.forks), 2)

    def test_misplaced_capture_is_not_bound_to_old_place(self):
        r, f = self.r, self.f
        from trail import Pose

        f.x = 4
        r.waiting_fork = (self.node, Pose(0, 0, 0), [500, 800])
        r.save_fork(*f.frame())
        self.assertEqual(len(r.trail.points), 1)

    def test_historical_duplicate_only_quarantines_affected_edges(self):
        from trail import Pose

        r, f = self.r, self.f
        t = r.trail
        t.capture(self.c.db, r.site, Pose(4, 0, 0), f.pic, "branch", self.node)
        t.capture(self.c.db, r.site, Pose(5, 0, 0), f.pic, "place", 10)
        self.c.db.traversed(r.site, t)
        t.capture(self.c.db, r.site, Pose(6, 0, 0), f.pic, "place", 11)
        self.c.db.traversed(r.site, t)
        sql = self.c.db.db
        self.assertEqual(sql.execute("SELECT count(*) FROM passages").fetchone()[0], 2)
        self.assertEqual(
            sql.execute("SELECT a,b FROM usable_passages").fetchall(), [(10, 11)]
        )


class Generation(unittest.TestCase):
    def setUp(self):
        import test_recovery_plan

        self.f = f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = f.r

    def test_stale_exposure_replaced_before_inference(self):
        r = self.r
        token = r.bind_step()
        r.handoff.end(token, True, False, {}, "search_detour", 1, [], stamp=10)
        with (
            patch.object(r, "register_route"),
            patch.object(r, "frame", return_value=(9.9, b"stale")),
            patch.object(
                r, "frame_after", side_effect=InterruptedError("new")
            ) as refresh,
            patch.object(r.c.db, "view", side_effect=AssertionError("stale")),
        ):
            with self.assertRaisesRegex(InterruptedError, "new"):
                r.observe(None)
        refresh.assert_called_once_with(10)

    def test_link_recovery_does_not_credit_old_attempt(self):
        from live import Run
        from trail import Pose

        r = self.r
        p = Pose(0, 0, 0)
        r.recovery_history.begin("same", p, "scan_left", 4, False)
        renewed = Run(r.c, r)
        self.addCleanup(renewed.tools.close)
        self.addCleanup(renewed.tree.close)
        self.assertIsNone(renewed.recovery_history.after("same", p, 6, True))

    def test_left_edge_may_extend_but_never_sends_right(self):
        import math
        from trail import Pose

        r, f = self.r, self.f
        r.replans = [(1, Pose(0.9, 0, 0), "scan_left")]
        f.yaw = math.radians(35)
        f.frame()
        with (
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(r, "execute_turn", side_effect=f.turn) as turn,
        ):
            self.assertTrue(
                r.replan(
                    {"action": "ambiguous", "arrival_edge": "scan_left"},
                    f.t,
                    f.pic,
                    "reframe",
                )
            )
        turn.assert_called_once_with(35)
