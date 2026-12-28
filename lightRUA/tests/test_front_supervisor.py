"""Real Open-RUA and mission loop, virtual sensor/feedback clock. No SDK calls."""

import math
import unittest
from unittest.mock import Mock, patch

import mission_runtime
import near_field
import test_recovery_plan
from run_contracts import MissionDeferred
from trail import Guide, Mark, Pose
from turns import Turn


class RecoveryLoop(unittest.TestCase):
    def setUp(self):
        fixture = test_recovery_plan.Recovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.r, self.c = r, c = fixture.r, fixture.c
        self.addCleanup(r.tools.close)
        self.addCleanup(r.tree.close)
        c.run_ready = True
        c.owner = "tab"
        c.camera.proximity = self.monitor = near_field.Monitor()
        self.addCleanup(self.monitor.close)
        self.time = 100.0
        self.issue_motion = True
        self.depth = lambda elapsed: "open"
        self.interfere = lambda: None
        self.t0 = 0
        self.yaw = 0
        self.commands, self.frames = [], []
        self.clock = Mock(monotonic=lambda: self.time, sleep=self.advance)
        c.last_beat = self.time
        c.feedback.trip = c.feedback.track.generation
        c.feedback.guard = Mock()
        c.feedback.track.ready = Mock(return_value=True)
        self.patch(type(r), "clock", self.clock)
        self.patch(c, "motor", Mock(ready=True, moving=False))
        self.patch(c.camera, "latest", lambda: (self.time, fixture.pic))
        self.patch(mission_runtime, "STAGES", (self.stage,))
        self.patch(r, "execute_turn", self.rotate)
        self.patch(r, "ask", Mock(side_effect=AssertionError("local replan only")))
        r.deadline = float("inf")
        r.j.current.update(kind="return", goal="返回起点")
        r.trail.active = Guide(
            [Mark(2, Pose(8, 0, 0), 2), Mark(1, Pose(0, -0.4, 0), 1)]
        )
        self.advance(0.05)

    def patch(self, target, name, value):
        p = patch.object(target, name, value)
        self.addCleanup(p.stop)
        p.start()

    def advance(self, delta):
        self.time += delta
        c = self.c
        c.last_beat = self.time
        t = self.time - self.t0
        if t >= 0.8:
            c.feedback.expected_stop = None
        c.feedback.track.rows.append(dict(t=self.time, x=8, y=0, yaw=self.yaw, mode=3))
        self.monitor.publish(self.time, near_field.Reading(self.depth(t)))
        if self.t0:
            self.interfere()

    def rotate(self, degrees):
        r, c = self.r, self.c
        self.commands.append(degrees)
        if len(self.commands) > 2:
            return True
        r.turn = Turn(degrees, self.yaw, c.feedback.trip)
        if self.issue_motion:
            r.motion_serial += 1
            self.yaw -= math.radians(67 if len(self.commands) == 1 else 34)
        self.t0 = self.time + 0.04
        self.time = self.t0
        self.monitor.publish(self.time, near_field.Reading("stop"))
        c.feedback.expected_stop = self.time
        r.plan = {"must": "drop"}
        r.stop_front(self.monitor.read(self.time), [0, 0, -0.8])
        r.check()

    def stage(self, run, turn):
        run.bind_step()
        self.assertIsNone(run.plan)
        self.assertIsNone(self.c.feedback.expected_stop)
        self.assertEqual(run.j.index, 1)
        self.frames.append(run.frame()[0])
        hint = run.trail.active.hint(Pose(8, 0, self.yaw))
        run.tools.call("turn_relative", hint["turn_deg"])
        return "new action"

    def test_two_partial_pivots_use_measured_residual_in_one_executor(self):
        self.assertEqual(self.r.execute(), "new action")
        self.assertEqual(self.commands, [-177, -110, -76])
        self.assertGreater(self.frames[1] - self.frames[0], 0.8)
        self.assertGreater(self.frames[2] - self.frames[1], 0.8)
        events = self.r.pending
        self.assertEqual(
            [e["phase"] for e in events if e["kind"] == "rua_replan"],
            ["observation_required", "ready_to_replan"] * 2,
        )
        self.assertEqual(
            [e["action"] for e in events if e["kind"] == "front_replan"],
            ["realign"] * 2,
        )
        self.assertFalse(self.c.motor.send.call_args.args[0][2])
        self.assertFalse(self.r.front_hold)

    def test_persistent_obstruction_keeps_original_mission_and_no_refresh(self):
        self.depth = lambda t: "stop"
        self.patch(self.r, "frame_after", Mock(side_effect=AssertionError))
        with self.assertRaises(MissionDeferred):
            self.r.execute()
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.r.j.index, 1)
        self.assertTrue(self.r.front_hold)
        self.assertTrue(any(e["kind"] == "front_deferred" for e in self.r.pending))

    def test_revoked_before_dispatch_still_observes_without_reporting_motion(self):
        self.issue_motion = False
        self.assertEqual(self.r.execute(), "new action")
        self.assertEqual(self.commands, [-177] * 3)
        events = self.r.pending
        self.assertFalse(any(e["kind"] == "rua_replan" for e in events))
        self.assertEqual(sum(e["kind"] == "front_replan" for e in events), 2)
        self.assertEqual(sum(e["kind"] == "skill_declined" for e in events), 2)

    def test_shutdown_while_waiting_has_priority(self):
        self.interfere = lambda: setattr(self.c, "active", False)
        with self.assertRaises(InterruptedError):
            self.r.execute()
        self.assertEqual(len(self.commands), 1)

    def test_new_exposure_while_draining_feedback_is_not_stale(self):
        def drain(now):
            if self.t0 and self.time < self.t0 + 0.04:
                self.advance(0.01)

        self.c.feedback.guard = drain
        self.assertEqual(self.r.execute(), "new action")

    def test_10hz_camera_precedes_depth_by_50ms(self):
        self.run_async_depth(0.075)

    def test_10hz_each_exposure_fresh_even_if_first_has_aged_by_third(self):
        self.run_async_depth(0.145)

    def run_async_depth(self, delay):
        def frame(age):
            return self.t0 + 0.1 * math.floor((self.time - self.t0 - age) / 0.1)

        original = self.monitor.publish

        def depth(stamp, reading):
            if reading.level == "stop":
                return original(stamp, reading)
            original(frame(delay), reading, ready_at=frame(delay) + delay)

        self.monitor.publish = depth
        self.c.camera.latest = lambda: (frame(0.025), b"rgb")
        self.assertEqual(self.r.execute(), "new action")
        self.assertEqual(len(self.commands), 3)

    def test_new_stop_during_refresh_revokes_preceding_clear_evidence(self):
        def refresh(stamp):
            self.depth = lambda t: "stop"
            self.advance(0.04)
            return self.time, b"rgb"

        self.r.frame_after = refresh
        with self.assertRaises(MissionDeferred):
            self.r.execute()
        self.assertEqual(len(self.commands), 1)
        self.assertFalse(any(e["kind"] == "front_replan" for e in self.r.pending))
        self.assertEqual(sum(e["kind"] == "front_deferred" for e in self.r.pending), 1)

    def test_cannot_resume_after_feedback_generation_change(self):
        self.interfere = lambda: setattr(self.c.feedback.track, "generation", 88)
        with self.assertRaises(MissionDeferred):
            self.r.execute()
        self.assertEqual(len(self.commands), 1)
        self.assertTrue(self.r.front_hold)

    def test_sensor_failure_then_clear_stays_revoked(self):
        self.depth = lambda t: "error" if 0.04 < t < 0.12 else "open"
        with self.assertRaises(MissionDeferred):
            self.r.execute()
        self.assertEqual(len(self.commands), 1)
        self.assertTrue(self.r.front_hold)


class Replanning(unittest.TestCase):
    def setUp(self):
        import test_navigation_stage

        f = test_navigation_stage.Dispatch()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r, self.c = f.r, f.c
        f.observe()
        r = f.r
        self.addCleanup(r.tools.close)
        self.addCleanup(r.tree.close)
        self.enterContext(patch.object(r, "frame_after", return_value=(1.01, f.pic)))
        self.enterContext(
            patch.object(r, "ask", side_effect=AssertionError("no repeated cloud call"))
        )
        self.enterContext(
            patch.object(r, "emit", side_effect=AssertionError("planning cannot emit"))
        )
        self.previous = r.grid.excluded.copy()
        r.trail.active.turns = 2
        self.c.feedback.track.rows[-1]["yaw"] = 0
        self.turn = mission_runtime.Turn(
            mission_runtime.LoopState(),
            None,
            kind="return",
            issue="对准未收敛",
            obs={"action": "relocalize", "route_alignment": "stalled"},
            stamp=1,
            jpeg=f.pic,
            action="relocalize",
        )

    def test_stall_replans_on_alternate_branch_without_blacklisting_original(self):
        r = self.r
        dest = r.trail.active.path[-1].node
        self.assertIs(
            mission_runtime.recover(r, self.turn), mission_runtime.Next.OBSERVE
        )
        self.assertGreater(max(m.pose.y for m in r.trail.active.path), 1.7)
        self.assertEqual(r.trail.active.path[-1].node, dest)
        self.assertTrue((r.grid.excluded == self.previous).all())
        self.assertEqual(r.j.index, 1)

    def test_stalled_route_on_explicit_retrace_remeasures_without_rewriting_path(self):
        r = self.r
        guide = r.trail.active
        r.text = "原路返回"
        self.assertIs(
            mission_runtime.recover(r, self.turn), mission_runtime.Next.OBSERVE
        )
        self.assertIs(guide, r.trail.active)
        self.assertTrue((r.grid.excluded == self.previous).all())
        self.assertEqual(guide.turns, 0)
        guide.turns = 2
        with self.assertRaises(MissionDeferred):
            mission_runtime.recover(r, self.turn)

    def test_already_aligned_measurement_does_not_trigger_grid_detour(self):
        r = self.r
        self.c.feedback.track.rows[-1]["yaw"] = math.pi
        guide = r.trail.active
        self.assertIs(
            mission_runtime.recover(r, self.turn), mission_runtime.Next.OBSERVE
        )
        self.assertIs(guide, r.trail.active)
        self.assertEqual(guide.turns, 0)

    def test_second_failure_does_not_select_original_failed_exit(self):
        r = self.r
        mission_runtime.recover(r, self.turn)
        alternate = r.trail.active
        alternate.turns = 2
        mission_runtime.recover(r, self.turn)
        self.assertIs(r.trail.active, alternate)
        self.assertTrue((r.grid.excluded == self.previous).all())

    def test_does_not_mutate_route_while_moving_after_authorization(self):
        c, r = self.c, self.r
        c.authorized = False

        def authorize():
            c.authorized = True
            c.motor = Mock(moving=True)

        self.enterContext(patch.object(r, "wait_authorization", side_effect=authorize))
        guide = r.trail.active
        with self.assertRaises(MissionDeferred):
            mission_runtime.recover(r, self.turn)
        self.assertIs(r.trail.active, guide)


class FullSpin(unittest.TestCase):
    def test_return_turn_restarts_from_feedback_after_two_transient_stops(self):
        import test_turns
        from live import Run
        from planner import Journey

        f = test_turns.TurnTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        c = f.c
        c.owner = "tab"
        c.authorized = c.run_ready = True
        c.last_beat = f.now
        motor = c.motor = Mock(ready=True, moving=False)
        monitor = c.camera.proximity = near_field.Monitor()
        self.addCleanup(monitor.close)
        monitor.publish(f.now, near_field.Reading("open"))
        r = c.worker = Run(c)
        for resource in (r.tree, r.tools, r.route_vision, r.prefetch):
            self.addCleanup(resource.close)
        r.j = Journey([dict(kind="return", goal="返回起点")], 1)
        r.here = 2
        track = f.fb.track
        r.trail.bind(track.generation)
        r.trail.active = Guide(
            [Mark(2, Pose(0, 0, 0), 2), Mark(1, Pose(-6, -0.3, 0), 1)]
        )
        r.trail.guide_index = r.j.index
        stops = [-65, -100]

        def send(speed, deadline=None):
            f.send(speed, deadline)
            motor.moving = any(speed)

        def tick(_seconds):
            self.assertLess(f.now, 118)
            f.sleep(0.05)
            c.last_beat = f.now
            trip = stops and math.degrees(track.rows[-1]["yaw"]) <= stops[0]
            monitor.publish(f.now, near_field.Reading("stop" if trip else "open"))
            if trip:
                stops.pop(0)
                if stops:
                    with c.lock:
                        r.control_tick(f.now)

        def capture(worker, view):
            view.pose = Pose.from_row(track.rows[-1])
            view.stamp, view.jpeg = worker.frame()
            view.generation = track.generation
            view.ranked, view.names, view.best_views = [], {1: "home", 2: "here"}, {}

        motor.send.side_effect = send
        stages = mission_runtime.STAGES
        with (
            patch.object(c.camera, "latest", lambda: (f.now, f.photo)),
            patch("live.time.monotonic", lambda: f.now),
            patch("live.time.sleep", tick),
            patch.object(r, "ask", side_effect=AssertionError("no cloud")),
            patch.object(r, "remember"),
            patch.object(r, "save_fork"),
            patch("observation_runtime.capture", side_effect=capture),
            patch("observation_runtime.match_places"),
            patch.object(
                mission_runtime,
                "STAGES",
                (
                    *stages[: stages.index(mission_runtime.assess_route) + 1],
                    lambda run, turn: turn.action,
                ),
            ),
        ):
            self.assertEqual(r.execute(), "navigate")
        self.assertFalse(stops)
        self.assertEqual(r.j.index, 0)
        self.assertFalse(motor.moving)
        self.assertLess(abs(r.hint["turn_deg"]), 8)
        self.assertTrue(all(not (x or y) and yaw <= 0 for x, y, yaw in f.commands))
        events = r.pending
        self.assertEqual(sum(e["kind"] == "front_brake" for e in events), 2)
        replans = [e["residual_deg"] for e in events if e["kind"] == "front_replan"]
        self.assertEqual(len(replans), 2)
        self.assertLess(-120, replans[0])
        self.assertLess(replans[0], replans[1])
        self.assertLess(replans[1], -65)
