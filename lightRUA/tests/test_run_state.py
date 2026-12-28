"""Offline ownership checks across pause, link recovery and stale callbacks."""

import time
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Mark, Pose


class WorkerOwnership(unittest.TestCase):
    def setUp(self):
        self.live = c = Live(":memory:", enabled=True)
        self.addCleanup(c.close)
        c.owner = "owner"
        c.last_seen = time.monotonic()
        c.active = True
        c.text = "去门口再回来"
        self.old = c.worker = r = Run(c)
        self.dispose(r)
        r.j = Journey(
            [dict(kind="go", goal="门口"), dict(kind="return", goal="回来")], 7
        )
        c.worker.telemetry.steps = r.j.steps
        r.executive.enter(0, r.j.current)
        r.trail.bind(3)
        r.trail.points.append(Mark(1, Pose(1, 0, 0), 7))
        r.trail.active = r.trail.guide(7)
        r.person = c.first = {"description": ["dark jeans"]}
        r.observations.append({"info": ["old"]})
        r.replans.append((0, Pose(1, 0, 0), "scan_left"))

    def dispose(self, run):
        for resource in (run.tree, run.tools, run.route_vision, run.prefetch):
            self.addCleanup(resource.close)

    def test_new_site_has_no_previous_run_budgets_or_output(self):
        c, old = self.live, self.old
        old._spend_call("review")
        c.command("stop", "owner")
        self.assertEqual(c.snapshot("owner")["cloud"]["background"], 1)
        c.command("site", "owner", site="北厅")
        view = c.snapshot("owner")
        self.assertEqual((view["calls"], view["cloud"]["background"]), (0, 0))
        self.assertEqual(view["index"], 0)
        self.assertEqual(view["steps"], [])

    def test_retired_statistics_cannot_charge_a_new_attempt(self):
        c, old = self.live, self.old
        c.command("stop", "owner")
        c.active = True
        c.worker = Run(c)
        self.dispose(c.worker)
        old._spend_call("review")
        self.assertEqual(c.snapshot("owner")["calls"], 0)

    def test_continuation_retains_data_without_sharing_owners(self):
        old, c = self.old, self.live
        old.handoff.epoch = 5
        old.executive.pending_aim = 12
        old.executive.landmark.independent = True
        old.j.confirmed = 7
        old.recovery_history.begin("key", Pose(0, 0, 0), "scan_left", 4, False)
        new = Run(c, old)
        self.dispose(new)
        self.assertIsNot(new.j, old.j)
        self.assertEqual(new.trail.id, old.trail.id)
        self.assertEqual(new.trail.points, old.trail.points)
        self.assertIs(new.trail.points[0], new.trail.active.path[0])
        self.assertIsNotNone(old.recovery_history.pending)
        self.assertIsNone(new.recovery_history.pending)
        self.assertIsNone(new.j.confirmed)
        self.assertEqual(old.j.confirmed, 7)
        self.assertIsNone(new.executive.pending_aim)
        self.assertFalse(new.executive.landmark.independent)
        self.assertTrue(old.executive.landmark.independent)
        self.assertEqual(old.executive.pending_aim, 12)
        self.assertEqual(new.handoff.epoch, 5)
        self.assertIsNone(new.handoff.active)
        for name in (
            "j",
            "trail",
            "executive",
            "candidates",
            "view_steps",
            "bound_objects",
            "recovery_history",
            "observations",
            "replans",
            "outcomes",
            "person",
            "extra_views",
        ):
            self.assertIsNot(getattr(new, name), getattr(old, name), name)
        old.j.steps[0]["goal"] = "错"
        old.person["description"].clear()
        old.observations[0]["info"].clear()
        old.trail.points.clear()
        self.assertEqual(new.j.current["goal"], "门口")
        self.assertEqual(new.person["description"], ["dark jeans"])
        self.assertEqual(new.observations[0]["info"], ["old"])
        self.assertEqual(len(new.trail.points), 1)

    def test_pause_seals_state_before_a_late_result(self):
        c, old = self.live, self.old
        c.command("pause", "owner")
        with self.assertRaises(InterruptedError):
            old.check()
        old.replans.clear()
        old.executive.seen_goal = True
        old.j.index = 1
        old.person["description"].clear()
        old.observations[0]["info"].clear()
        with (
            patch.object(Run, "start"),
            patch.object(
                c.camera, "latest", return_value=(time.monotonic(), adapters.sample())
            ),
        ):
            c.command("resume", "owner")
        new = c.worker
        self.dispose(new)
        self.assertEqual(len(new.replans), 1)
        self.assertFalse(new.executive.seen_goal)
        self.assertEqual(new.j.index, 0)
        self.assertEqual(new.observations[0]["info"], ["old"])
        self.assertEqual(c.first["description"], ["dark jeans"])
        self.assertIsNot(c.first, old.person)
        self.assertIsNot(new.person, old.person)
        self.assertFalse(c.authorized)

    def test_completed_console_never_reads_a_retired_worker(self):
        c, old = self.live, self.old
        old.record("search_choice", source="candidate", degrees=20)
        c.command("stop", "owner")
        old.diagnostics["choice"]["degrees"] = 45
        old.executive.replan = {"reason": "late"}
        report = c.snapshot("owner")
        self.assertEqual(report["harness"]["choice"]["degrees"], 20)
        self.assertNotIn("replan", report["execution"])
        self.assertIsNone(c.worker)
        c.command("site", "owner", site="南厅")
        self.assertNotIn("choice", c.snapshot("owner")["harness"])

    def test_mission_and_display_are_independently_writable(self):
        from mission_runtime import initialize
        c, run = self.live, self.old
        initialize(run)
        self.assertEqual(c.worker.telemetry.steps, run.j.steps)
        c.worker.telemetry.steps[0]["goal"] = "修改显示"
        self.assertEqual(run.j.current["goal"], "门口")

    def test_late_sighting_cannot_change_the_next_task_or_its_memory(self):
        c, old = self.live, self.old
        c.worker = Run(c)
        self.dispose(c.worker)
        old.tracking_first = True
        old.person = dict(goal="上一位", last=None)
        old.last_sighting = (1, adapters.sample(), Pose(0, 0, 0), c.feedback.track.generation)
        with patch.object(c.db, "save", return_value=44) as save:
            old.commit_sighting()
        save.assert_not_called()
        self.assertIsNone(c.worker.telemetry.current)

    def test_snapshot_is_detached_in_both_directions(self):
        c, old = self.live, self.old
        old.executive.replan = {"sequence": ["inspect"]}
        c.worker.telemetry.pred = {"waypoints": [[0, 1, 2]]}
        c.worker.telemetry.cloud["latency"] = {"calls": [1]}
        c.worker.telemetry.guidance = {"next": [3]}
        c.worker.telemetry.retrieval = [{"id": 18}]
        with patch("live.link_up", return_value=None):
            state = c.snapshot("owner")
        state["steps"][0]["goal"] = "obsolete"
        state["pred"]["waypoints"][0][2] = 9
        state["execution"]["replan"]["sequence"].append("retry")
        c.worker.telemetry.cloud["latency"]["calls"].append(2)
        c.worker.telemetry.guidance["next"].clear()
        c.worker.telemetry.retrieval[0]["id"] = 1
        self.assertEqual(old.j.current["goal"], "门口")
        self.assertEqual(c.worker.telemetry.pred["waypoints"][0], [0, 1, 2])
        self.assertEqual(old.executive.replan, {"sequence": ["inspect"]})
        self.assertEqual(state["cloud"]["latency"]["calls"], [1])
        self.assertEqual(state["guidance"]["next"], [3])
        self.assertEqual(state["retrieval"][0]["id"], 18)

    def test_new_attempt_cannot_consume_another_site_or_modes_snapshot(self):
        c = self.live
        c.command("pause", "owner")
        point = c.paused_run
        self.assertFalse(c.active)
        self.assertFalse(c.authorized)
        with self.assertRaises(ValueError):
            point.restore("other", point.drive)
        with self.assertRaises(ValueError):
            point.restore(point.site, not point.drive)
        c.command("site", "owner", site="different")
        self.assertIsNone(c.first)
        self.assertIsNone(c.paused_run)
        with self.assertRaises(ValueError):
            c.command("resume", "owner")
        self.assertFalse(c.active)

    def test_only_explicit_turn_progress_survives(self):
        from turns import Turn

        c, old = self.live, self.old
        old.turn = Turn(80, 0.4, 3, 19)
        old.monitor.progress = 2
        old.plan = {"move": True}
        old.reference = b"stale"
        old.visual_hint = (1, 0)
        old.continuation = object()
        old.pending_rays.append((3, "stale"))
        old.watch_guide = old.trail.active
        old.approach_due = True
        old.calls_in_flight[7] = "old"
        old.prefetch_stamp = 24
        old.park_check = (0, 3)
        r = Run(c, old)
        self.dispose(r)
        self.assertIsNone(r.turn)
        self.assertTrue(r.parked_goal())
        self.assertIsNone(r.plan)
        self.assertIsNone(r.reference)
        self.assertIsNone(r.visual_hint)
        self.assertIsNone(r.continuation)
        self.assertEqual(r.pending_rays, [])
        self.assertIsNone(r.watch_guide)
        self.assertFalse(r.approach_due)
        self.assertEqual(r.calls_in_flight, {})
        self.assertEqual(r.prefetch_stamp, -1)
        for name in (
            "monitor",
            "tree",
            "tools",
            "handoff",
            "journal",
            "route_vision",
            "prefetch",
            "observation_cache",
            "decisions",
            "window",
            "belief",
        ):
            self.assertIsNot(getattr(r, name), getattr(old, name), name)
        old.j.current["kind"] = "turn"
        r = Run(c, old)
        self.dispose(r)
        self.assertIsNot(r.turn, old.turn)
        self.assertEqual(r.turn, old.turn)
        old.turn.actual = -1
        self.assertEqual(r.turn.actual, 19)

    def test_stop_then_new_task_inherits_only_detached_first_person(self):
        c, old = self.live, self.old
        c.command("stop", "owner")
        self.assertIsNone(c.paused_run)
        old.j.steps.clear()
        old.person["description"].clear()
        self.assertEqual(len(c.snapshot("owner")["steps"]), 2)
        with (
            patch.object(Run, "start"),
            patch.object(
                c.camera, "latest", return_value=(time.monotonic(), adapters.sample())
            ),
        ):
            c.command("preview", "owner", "新任务")
        fresh = c.worker
        self.dispose(fresh)
        self.assertIsNone(fresh.j)
        self.assertNotEqual(fresh.trail.id, old.trail.id)
        self.assertEqual(c.first["description"], ["dark jeans"])
        self.assertFalse(c.authorized)
        self.assertFalse(fresh.observations)
        self.assertFalse(fresh.replans)
