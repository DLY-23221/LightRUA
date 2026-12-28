"""Replay a braked return turn without camera, cloud, or hardware."""

import math
import unittest
from unittest.mock import patch

import mission_runtime
import observation_route
import route_alignment
from live import Live, Run
from observation_runtime import Observation
from planner import Journey
from run_contracts import MissionDeferred, Refresh
from trail import Guide, Mark, Pose, paired_pose

# A measured reverse leg. The last two poses follow separate braked turns.
PATH = [
    Mark(2105, Pose(7.92551, 1.54867, 0.30206), 244),
    Mark(2103, Pose(6.20276, 0.90083, 0.43680), None),
    Mark(2101, Pose(4.24914, 0.50331, 0.09969), None),
    Mark(2099, Pose(2.41377, 0.27429, 0.16032), 243),
    Mark(2096, Pose(0.14521, -0.01538, 0.09361), 242),
]
POSES = [
    PATH[0].pose,
    Pose(8.01331, 1.53656, -0.86498),
    Pose(8.04756, 1.51433, -1.45386),
]


class Alignment(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = self.worker()
        r.j = Journey([{"kind": "return", "goal": "返回起点"}], 242)
        r.here = 244
        r.trail.bind(c.feedback.track.generation)
        r.trail.active = Guide(PATH)
        r.trail.guide_index = r.j.index

    def worker(self, old=None):
        self.r = self.c.worker = r = Run(self.c, old)
        for resource in (r.tree, r.tools, r.route_vision, r.prefetch):
            self.addCleanup(resource.close)
        return r

    def observe(self, pose, stamp, *, recheck=None):
        r = self.r
        view = Observation(
            242,
            recheck,
            None,
            lambda *_: False,
            paired_pose,
            pose=pose,
            stamp=stamp,
            generation=r.trail.generation,
            guide=r.trail.active,
            jpeg=b"scene",
            names={244: "current", 243: "via", 242: "home"},
            step=r.j.current,
            ranked=[],
        )
        observation_route.bind_route(r, view)
        view.ctx = {"current": view.step, "destination": view.dest, "route": r.hint}
        result = observation_route.try_local_route(r, view)
        if result is None or result is Refresh.RETRY:
            return result
        obs, stamp, jpeg = result
        return mission_runtime.Turn(
            mission_runtime.LoopState(),
            view.different,
            kind=view.step["kind"],
            dest=view.dest,
            action=obs["action"],
            obs=obs,
            stamp=stamp,
            jpeg=jpeg,
        )

    def brake(self, turn):
        def interrupt(angle):
            self.c.feedback.track.record = {"turn_commands": [[turn.stamp + 0.1, -0.4]]}
            raise MissionDeferred("近场制动")

        with (
            patch.object(self.r, "execute_turn", side_effect=interrupt),
            self.assertRaisesRegex(MissionDeferred, "近场制动"),
        ):
            mission_runtime.assess_route(self.r, turn)

    def test_repeated_brake_with_real_progress_recomputes_residual_across_resumes(self):
        for stamp, (pose, angle) in enumerate(
            zip(POSES, [-177, -111, -78], strict=True), 1
        ):
            turn = self.observe(pose, stamp)
            self.assertIsNotNone(turn)
            self.assertEqual(turn.action, "align")
            self.assertEqual(self.r.hint["frame"], 2103)
            self.assertEqual(self.r.hint["turn_deg"], angle)
            self.assertEqual(self.r.trail.active.turns, 0)
            if stamp < len(POSES):
                self.c.authorized = True
                self.brake(turn)
                self.c.authorized = False
                self.worker(self.r)
        self.assertIsNone(self.c.motor)
        self.assertFalse(self.c.authorized)

    def test_unapproved_alignment_still_reaches_the_existing_authorization_gate(self):
        self.c.authorized = False
        turn = self.observe(POSES[0], 1)
        self.assertIsNotNone(turn)
        with (
            patch.object(self.r, "await_stop"),
            patch.object(
                self.r, "wait_authorization", side_effect=RuntimeError("未授权")
            ),
            patch.object(self.r, "emit") as emit,
            self.assertRaisesRegex(RuntimeError, "未授权"),
        ):
            mission_runtime.assess_route(self.r, turn)
        emit.assert_not_called()
        self.assertIsNone(self.c.motor)
        self.assertEqual(self.r.trail.active.turns, 0)

    def test_rejected_preparation_and_repeat_observations_do_not_spend_turns(self):
        with patch.object(self.r, "execute_turn", return_value=None):
            for stamp in range(1, 5):
                turn = self.observe(POSES[0], stamp)
                self.assertEqual(
                    mission_runtime.assess_route(self.r, turn),
                    mission_runtime.Next.OBSERVE,
                )
                self.assertEqual(self.r.trail.active.turns, 0)

    def test_two_unproductive_turns_request_relocalization_not_translation(self):
        for stamp in (1, 2):
            turn = self.observe(POSES[0], stamp)
            self.assertEqual(turn.action, "align")
            self.brake(turn)
            self.worker(self.r)
        stuck = self.observe(POSES[0], 3)
        self.assertIsNotNone(stuck)
        self.assertEqual(stuck.action, "relocalize")
        self.assertEqual(stuck.obs["route_alignment"], "stalled")
        with patch.object(self.r.tools, "call") as tool:
            mission_runtime.assess_route(self.r, stuck)
        tool.assert_not_called()
        self.assertTrue(stuck.issue)
        self.assertEqual(stuck.loop.retries, 2)
        self.assertFalse(self.r.j.done)
        self.assertIsNone(self.r.j.confirmed)
        self.assertEqual(self.observe(POSES[0], 4).action, "relocalize")
        self.assertEqual(self.r.trail.active.turns, 2)

    def test_same_frame_after_an_issued_turn_cannot_drive_a_second_turn(self):
        self.brake(self.observe(POSES[0], 1))
        self.assertIs(self.observe(POSES[0], 1), Refresh.RETRY)
        self.assertEqual(self.r.trail.active.turns, 0)
        self.assertIs(self.observe(PATH[1].pose, 1.05), Refresh.RETRY)
        self.assertEqual(self.r.trail.active.cursor, 1)
        turn = self.observe(POSES[1], 2)
        self.assertEqual(turn.action, "align")

    def test_rechecking_the_same_pose_does_not_consume_a_second_receipt(self):
        self.brake(self.observe(POSES[0], 1))
        self.worker(self.r)
        for stamp in (2, 3, 4):
            self.assertEqual(self.observe(POSES[0], stamp).action, "align")
            self.assertEqual(self.r.trail.active.turns, 1)

    def test_oscillation_does_not_renew_budget_but_a_new_edge_does(self):
        guide = self.r.trail.active
        self.observe(POSES[2], 1)
        route_alignment.issued(guide, self.r.hint, 1)
        self.observe(POSES[1], 2)
        route_alignment.issued(guide, self.r.hint, 2)
        self.assertEqual(self.observe(POSES[2], 3).action, "relocalize")
        self.assertTrue(route_alignment.stalled(guide))
        self.observe(PATH[1].pose, 4)
        self.assertFalse(route_alignment.stalled(guide))
        self.assertGreater(guide.cursor, 1)

    def test_successful_alignment_then_later_detour_uses_a_fresh_baseline(self):
        guide = self.r.trail.active
        turn = self.observe(POSES[0], 1)
        with patch.object(self.r, "execute_turn", return_value=True):
            mission_runtime.assess_route(self.r, turn)
        self.assertEqual(self.observe(Pose(7.9, 1.5, -2.8), 2).action, "navigate")
        self.assertIsNone(guide.alignment)
        self.assertEqual(self.observe(POSES[1], 3).action, "align")
        route_alignment.issued(guide, self.r.hint, 3)
        self.assertEqual(self.observe(POSES[2], 4).action, "align")
        self.assertEqual(guide.turns, 0)

    def test_cloud_navigation_conflicting_with_stalled_heading_requests_replanning(
        self,
    ):
        guide = self.r.trail.active
        guide.turns = 2
        turn = self.observe(POSES[0], 1)
        turn.obs = {"action": "navigate", "match": 0}
        turn.action = "navigate"
        mission_runtime.assess_route(self.r, turn)
        self.assertEqual(turn.obs["route_alignment"], "stalled")
        self.assertEqual(turn.issue, route_alignment.STALLED)
        route_alignment.reset(guide)
        self.assertEqual(self.observe(POSES[0], 2).action, "align")

    def test_reacquisition_waits_for_consent_and_reuses_the_bound_route(self):
        r, c = self.r, self.c
        c.authorized = False
        guide = r.trail.active
        guide.turns = 2
        turn = self.observe(POSES[0], 1)
        mission_runtime.assess_route(r, turn)
        c.feedback.track.rows.append({"t": 2, **vars(POSES[2])})
        with (
            patch.object(r, "await_stop"),
            patch.object(
                r,
                "wait_authorization",
                side_effect=lambda: setattr(c, "authorized", True),
            ) as authorize,
            patch.object(r, "frame_after", return_value=(2, b"new frame")),
            patch.object(c.db, "block") as block,
            patch.object(r, "emit") as emit,
        ):
            self.assertIs(
                mission_runtime.recover(r, turn), mission_runtime.Next.OBSERVE
            )
        authorize.assert_called_once()
        block.assert_not_called()
        emit.assert_not_called()
        self.assertIs(r.trail.active, guide)
        self.assertIsNone(r.j.confirmed)
        self.assertEqual(self.observe(POSES[2], 3).action, "align")
        self.assertEqual(r.hint["turn_deg"], -78)

    def test_revisit_has_the_same_pre_authorization_local_planning_as_return(self):
        self.r.j.current.update(kind="revisit", goal="重访")
        self.r.j.saved["重访"] = 242
        self.c.authorized = False
        self.assertEqual(self.observe(POSES[0], 1).action, "align")
        self.assertIsNone(self.c.motor)

    def test_within_heading_tolerance_uses_local_navigation_without_claiming_arrival(
        self,
    ):
        self.c.authorized = False
        turn = self.observe(Pose(7.92551, 1.54867, -math.pi + 0.36), 1)
        self.assertIsNotNone(turn)
        self.assertEqual(turn.action, "navigate")
        self.assertEqual(turn.obs["match"], 0)
        self.assertIsNone(self.c.motor)
        self.assertFalse(self.r.j.done)

    def test_no_new_authority_for_unknown_pose_preview_or_terminal_review(self):
        self.c.authorized = False
        self.assertIsNone(self.observe(Pose(7.9, 5, 0), 1))
        self.assertIsNone(self.observe(PATH[-1].pose, 2))
        self.r.trail.active = Guide(PATH)
        self.r.drive = False
        self.assertIsNone(self.observe(POSES[0], 3))
        self.r.drive = True
        self.r.trail.generation += 1
        with self.assertRaisesRegex(RuntimeError, "参考系"):
            self.observe(POSES[0], 4)
