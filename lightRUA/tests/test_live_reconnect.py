import time
import unittest
from unittest.mock import patch, MagicMock
from live import Live, Run
from planner import Journey
import adapters


class Reconnect(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:", enabled=True)
        self.addCleanup(c.close)
        self.pic = adapters.sample()
        self.link = patch("live.link_up", return_value=True).start()
        self.addCleanup(patch.stopall)
        self.start = patch.object(Run, "start").start()
        patch.object(c.camera, "start").start()
        patch.object(c.feedback, "start").start()
        c.owner = "owner"
        c.last_seen = c.last_beat = time.monotonic()
        c.active = c.driving = c.authorized = c.run_ready = True
        self.old = c.worker = r = Run(c)
        self.origin = c.db.save(c.site, "起点", self.pic)
        r.j = Journey(
            [
                dict(kind="go", goal="第一站"),
                dict(kind="go", goal="第二站"),
                dict(kind="return", goal="回起点"),
            ],
            self.origin,
        )
        self.c.worker.telemetry.index = r.j.index = 1
        r.executive.enter(1, r.j.current)
        r.trail.bind(0)
        r.plan = {"pending": True}
        c.feedback.trip = 0
        self.motor = c.motor = MagicMock()
        self.rows()

    def rows(self, pub=1):
        t = time.monotonic()
        tr = self.c.feedback.track
        tr.rows.clear()
        for i in range(15, -1, -1):
            ts = t - i * 0.05
            tr.add(
                dict(
                    t=ts,
                    source=int(ts * 1e9),
                    pub=pub,
                    speed=0,
                    omega=0,
                    x=0,
                    y=0,
                    yaw=0,
                    mode=3,
                    error=0,
                )
            )

    def hold(self):
        c = self.c
        c.tick()
        self.assertTrue(c.active and c.reconnecting)
        c.reconnecting.stopper.join(1)
        self.motor.close.assert_called_once()
        self.assertIsNone(self.old.plan)
        with self.assertRaises(InterruptedError):
            self.old.check()

    def recover(self):
        c = self.c
        c.reconnecting.since -= 2
        self.rows()
        now = time.monotonic()
        c.camera.put(now, self.pic)
        c.tick()
        self.start.assert_not_called()
        c.command(
            "heartbeat",
            "owner",
            version=c.version,
            pulse=2,
            sent_ms=time.time() * 1000,
            frame_stamp=now,
        )
        c.tick()

    def test_camera_hold_then_fresh_plan(self):
        self.hold()
        self.recover()
        self.start.assert_called_once()
        self.assertIsNot(self.c.worker, self.old)
        self.assertIsNot(self.c.worker.j, self.old.j)
        self.assertEqual(vars(self.c.worker.j), vars(self.old.j))
        self.assertIsNot(self.c.worker.j.steps, self.old.j.steps)
        self.assertEqual(self.c.worker.j.steps, self.c.worker.telemetry.steps)
        self.assertIsNot(self.c.worker.j.steps, self.c.worker.telemetry.steps)
        self.assertEqual(self.c.worker.j.index, 1)
        with self.assertRaises(InterruptedError):
            self.old.check()
        self.motor.send.assert_not_called()

    def test_map_during_link_wait_never_projects_revoked_worker(self):
        c = self.c
        run = self.old.trail.id
        self.old.telemetry.local = "old instruction"
        self.old.telemetry.guidance = {"turn": 10}
        self.hold()
        state = c.snapshot("owner")
        self.assertEqual(state["local"], "")
        self.assertIsNone(state["guidance"])
        self.old.observed_path = [9, 8]
        self.old.here = 7
        with patch.object(c._map, "read", return_value={}) as project:
            c.spatial_view()
        _, selected, layer = project.call_args.args
        self.assertEqual(selected, run)
        self.assertIsNone(layer.robot)
        self.assertEqual(layer.itinerary, [])
        self.assertEqual(layer.plan, [])

    def test_late_result_during_link_wait_cannot_change_restored_mission(self):
        self.old.here = 42
        self.old._spend_call("review")
        deadline = self.old.deadline
        self.hold()
        self.old._spend_call("review")
        self.assertEqual(self.c.snapshot("owner")["calls"], 1)
        self.old.deadline = -1
        self.old.j.index = 2
        self.old.j.steps[1]["goal"] = "错"
        self.old.here = None
        self.recover()
        self.start.assert_called_once()
        fresh = self.c.worker
        self.assertEqual(fresh.deadline, deadline)
        self.assertEqual(fresh.here, 42)
        self.assertEqual(self.c.snapshot("owner")["calls"], 1)
        self.assertEqual(fresh.j.index, 1)
        self.assertEqual(fresh.j.current["goal"], "第二站")
        self.motor.send.assert_not_called()

    def test_hold_revokes_cloud_and_handoff_before_new_owner_starts(self):
        c, old = self.c, self.old
        token = old.bind_step()
        old.calls_in_flight["pending"] = "observe"
        self.c.worker.telemetry.scene = self.c.worker.telemetry.local = "stale"
        self.c.worker.telemetry.retrieval = {"trajectory": "old"}
        self.hold()
        self.assertIsNone(old.handoff.active)
        self.assertTrue(old.prefetch.closed)
        self.assertFalse(old.calls_in_flight)
        self.recover()
        fresh = c.worker
        self.assertFalse(self.c.worker.telemetry.scene or self.c.worker.telemetry.local or self.c.worker.telemetry.retrieval)
        self.assertIsNone(fresh.handoff.active)
        again = fresh.bind_step()
        self.assertGreater(again.epoch, token.epoch)
        self.assertIsNone(fresh.handoff.end(token, False, False, {}, "old", 0, []))
        self.assertIsNone(fresh.handoff.report)
        calls = [
            row["call_id"]
            for row in c.db.events(old.site, old.trail.id)
            if row["kind"] == "cloud_cancel"
        ]
        self.assertEqual(calls, ["pending"])
        self.motor.send.assert_not_called()

    def test_cancel_during_hold(self):
        self.hold()
        self.c.command("stop", "owner")
        self.c.tick()
        self.assertFalse(self.c.active)
        self.start.assert_not_called()

    def test_worker_races_tick(self):
        with self.assertRaises(InterruptedError):
            self.old.frame()
        self.assertTrue(self.c.reconnecting)

    def test_lost_page_cannot_resume(self):
        self.hold()
        self.c.last_beat -= 1
        self.c.tick()
        self.assertFalse(self.c.active)
        self.start.assert_not_called()

    def test_carrier_gap_rebuilds_remaining_graph_without_stale_motion(self):
        self.link.return_value = False
        self.hold()
        self.c.feedback.track.fail("里程断流")
        self.link.return_value = True
        self.recover()
        self.start.assert_called_once()
        r = self.c.worker
        self.assertNotEqual(self.old.trail.id, r.trail.id)
        self.assertEqual(r.j.current["goal"], "第二站")
        self.assertIn(self.origin, r.j.saved.values())
        self.assertIsNone(r.plan)

    def test_motor_fault_does_not_auto_resume(self):
        self.motor.close.side_effect = RuntimeError("StopMove failed")
        self.hold()
        self.c.tick()
        self.assertTrue(self.c.fault)
        self.start.assert_not_called()

    def test_long_dropout_does_not_consume_stop_observation_window(self):
        c = self.c
        c.feedback.command_since = time.monotonic()
        self.link.return_value = False
        self.hold()
        c.feedback.track.fail("里程断流")
        c.feedback.expected_stop -= 6
        c.tick()
        self.assertTrue(c.active and c.reconnecting)
        self.link.return_value = True
        self.recover()
        self.start.assert_called_once()

    def test_stale_display_or_changed_source_cannot_resume(self):
        self.hold()
        c = self.c
        c.reconnecting.since -= 2
        self.rows(pub=2)
        now = time.monotonic()
        c.camera.put(now, self.pic)
        c.command(
            "heartbeat",
            "owner",
            version=c.version,
            pulse=1,
            sent_ms=time.time() * 1000,
            frame_stamp=now - 5,
        )
        c.tick()
        self.start.assert_not_called()
        c.command(
            "heartbeat",
            "owner",
            version=c.version,
            pulse=2,
            sent_ms=time.time() * 1000,
            frame_stamp=now,
        )
        c.tick()
        self.assertFalse(c.active)
        self.start.assert_not_called()

    def test_viewer_hold_requires_owner(self):
        c = self.c
        c.command(
            "hold", "other", version=c.version, pulse=1, sent_ms=time.time() * 1000
        )
        self.assertFalse(c.reconnecting)
        c.command(
            "hold", "owner", version=c.version, pulse=1, sent_ms=time.time() * 1000
        )
        self.assertTrue(c.reconnecting)

    def test_brief_odom_timeout_keeps_home_but_not_motion(self):
        c = self.c
        tr = c.feedback.track
        c.camera.put(time.monotonic(), self.pic)
        old = dict(tr.rows[-1])
        old["t"] -= 1.05
        old["source"] -= 1050000000
        old["x"] = -0.17
        tr.last_sample = tr.rows[-1] = old
        tr.check(time.monotonic() - 0.83)
        self.hold()
        self.assertEqual(c.reconnecting.reason, "里程断流")
        self.recover()
        self.start.assert_called_once()
        self.assertIsNot(c.worker.j, self.old.j)
        self.assertEqual(vars(c.worker.j), vars(self.old.j))
        self.assertIsNot(c.worker.trail, self.old.trail)
        self.assertEqual(c.worker.trail.id, self.old.trail.id)
        self.assertEqual(c.worker.trail.points, self.old.trail.points)
        self.assertEqual(self.old.trail.generation, 0)
        self.assertEqual(c.worker.trail.generation, tr.generation)
        self.assertEqual(c.worker.j.steps[2]["kind"], "return")
        self.assertIsNone(c.worker.plan)
        self.motor.send.assert_not_called()

    def test_rejoin_rejects_pose_jump_long_gap_and_clock_jump(self):
        tr = self.c.feedback.track
        first = tr.rows[0]
        for changes in [
            dict(x=1),
            dict(yaw=2),
            dict(pub=2),
            dict(source=first["source"] - 900000000),
            dict(t=first["t"] - 2),
        ]:
            old = dict(first, t=first["t"] - 0.3, source=first["source"] - 300000000)
            old.update(changes)
            self.assertFalse(tr.bridges_gap(old))
