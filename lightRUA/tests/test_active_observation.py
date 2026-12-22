"""Recovery after the second station disappeared behind the camera bracket, 256d281b."""

import math
import time
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from navigation import Executive
from planner import Journey
from trail import Pose


class ActiveObservation(unittest.TestCase):
    def setUp(self):
        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = self.r = c.worker = Run(c)
        self.pic = adapters.sample()
        self.gen = c.feedback.track.generation
        self.pose = Pose(2.703, -0.717, 0.374)
        r.j = Journey(
            [
                dict(kind="go", goal="绿植立柱"),
                dict(kind="go", goal="白门左边的红色灭火器"),
                dict(kind="return", goal="返回起点"),
            ],
            None,
        )
        r.j.index = 1
        r.j.previous_place = r.here = c.db.save(c.site, "绿植立柱", self.pic)
        ex = r.executive
        ex.enter(0, r.j.steps[0])
        ex.landmark.accept(
            dict(
                action="arrived",
                target_visible=True,
                target_identity="绿植",
                target_x=710,
                base_y=750,
            ),
            self.pose,
            self.gen,
            self.pic,
        )
        ex.note(1, 893, Pose(2.698, -0.720, 0.3738), self.pic, self.gen)
        ex.enter(1, r.j.current)

    def test_heading_wrap_sign_and_invalid_memory(self):
        ex = self.r.executive
        self.assertEqual(ex.look_direction(self.pose, self.gen), (-39, "sighting"))
        self.assertIsNone(ex.look_direction(self.pose, self.gen + 1))
        self.assertIsNone(ex.look_direction(Pose(8, 1, 0), self.gen))
        ex.note(1, 250, Pose(1, 2, 3.12), self.pic, self.gen)
        self.assertEqual(
            ex.look_direction(Pose(1, 2, -3.12), self.gen), (23, "sighting")
        )
        ex.landmark.last_ray = (self.pose, self.pose.yaw + 0.29, self.gen)
        self.assertEqual(ex.look_direction(self.pose, self.gen), (17, "lock"))
        ex.enter(2, self.r.j.steps[2])
        self.assertIsNone(ex.look_direction(self.pose, self.gen))

    def simulate(self, action="help", exit_path="unknown", change=False):
        c, r = self.c, self.r
        trace = []

        def ask(tool, ctx, images):
            trace.append(tool)
            if tool == "observe" and change:
                c.version = "replaced"
            if tool == "inspect_view":
                return dict(visible=True, near_ramp=False, ramp_path="none")
            self.assertEqual(ctx["current"], r.j.steps[1])
            if "turn" not in trace:
                return dict(
                    action=action,
                    target_visible=False,
                    near_ramp=False,
                    clear_leg=False,
                    aim_x=500,
                    ramp_path="none",
                    exit_path=exit_path,
                    scene="绿植",
                    match=r.here,
                    evidence="遮挡",
                    instruction="Stop.",
                )
            self.assertLessEqual(abs(ctx["prior_sighting"]["bearing_deg"]), 1)
            return dict(
                action="navigate",
                target_identity="灭火器",
                base_y=520,
                target_x=500,
                target_consistent=True,
                target_visible=True,
                near_ramp=False,
                clear_leg=True,
                aim_x=500,
                ramp_path="none",
                exit_path="clear",
                scene="白门",
                match=r.here,
                evidence="重新可见",
                instruction="Walk to the extinguisher.",
            )

        def turn(angle):
            trace.append("turn")
            self.assertEqual(angle, -39)
            self.assertIsNone(r.j.confirmed)
            self.pose = Pose(
                self.pose.x, self.pose.y, self.pose.yaw + math.radians(angle)
            )
            return True

        def move(*args):
            trace.append("move")
            raise InterruptedError

        def wait(*args):
            trace.append("wait")
            raise InterruptedError

        with (
            patch("live.paired_pose", side_effect=lambda *a: self.pose),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch.object(r, "wait_for_scene", side_effect=wait),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "execute_turn", side_effect=turn),
            patch.object(r, "segment", side_effect=move),
        ):
            try:
                r.execute()
            except InterruptedError:
                pass
        self.assertEqual(r.j.index, 1)
        return trace

    def test_reobserve_before_translating(self):
        self.assertEqual(
            self.simulate(),
            ["observe", "turn", "observe", "inspect_view", "move"],
        )

    def test_prior_id_cannot_shift_during_stationary_turn(self):
        r, c = self.r, self.c
        other = c.db.save(c.site, "绿植另一视角", self.pic)
        obs = dict(
            action="navigate",
            target_visible=True,
            target_identity="灭火器",
            target_consistent=True,
            aim_x=620,
            target_x=635,
            base_y=480,
            scene="绿植",
            instruction="Walk toward the extinguisher.",
            evidence="可见",
            near_ramp=False,
            ramp_path="none",
            clear_leg=True,
            exit_path="clear",
            match=other,
        )
        with (
            patch.object(c.vision, "match", return_value=([(other, 0.91)], {})),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch("live.paired_pose", return_value=self.pose),
            patch.object(
                r,
                "ask",
                side_effect=[
                    obs,
                    dict(visible=True, near_ramp=False, ramp_path="none"),
                ],
            ),
        ):
            new, _, _ = r.observe(None)
            self.assertEqual(new["match"], r.here)
            self.assertNotEqual(new["match"], other)

    def test_disconnected_route_never_starts_from_blocked_node(self):
        r, c = self.r, self.c
        dest = c.db.save(c.site, "起点", self.pic, r.here)
        c.db.block(c.site, r.here, dest, r.trail.id)
        r.disconnected_route = True
        for match in (0, r.here):
            with self.subTest(match=match):
                self.assertTrue(
                    r.observation_issue(
                        dict(action="navigate", match=match), dest, 1, self.pic
                    )
                )

    def test_legacy_cloud_verdict_does_not_block_a_memory_turn(self):
        self.assertEqual(
            self.simulate(exit_path="blocked")[:3], ["observe", "turn", "observe"]
        )

    def test_blocked_path_can_trigger_look_not_forward(self):
        self.assertEqual(
            self.simulate(action="blocked")[:3], ["observe", "turn", "observe"]
        )

    def test_cancel_during_probe(self):
        self.assertEqual(self.simulate(change=True), ["observe"])

    def test_no_turn_when_pose_unavailable(self):
        r = self.r
        with patch.object(r, "execute_turn") as turn:
            self.assertFalse(r.look_from_memory({}, 2, self.pic))
            turn.assert_not_called()

    def test_no_turn_when_not_authorized(self):
        self.c.authorized = False
        with patch.object(self.r, "execute_turn") as turn:
            self.assertFalse(self.r.look_from_memory({}, 2, self.pic))
            turn.assert_not_called()

    def test_preview_never_moves(self):
        self.r.drive = self.c.driving = self.c.authorized = False
        self.assertFalse(set(self.simulate()) & {"turn", "move", "inspect_pivot"})

    def test_arrival_duplicate_history_id_is_not_an_instruction_to_move_closer(self):
        c, r = self.c, self.r
        r.j = Journey(r.j.steps, None)
        r.executive = Executive()
        r.executive.enter(0, r.j.current)
        first = r.here
        second = c.db.save(c.site, "之前的绿植照片", self.pic)

        def arrived(node, x):
            return dict(
                action="arrived",
                match=node,
                target_consistent=True,
                target_visible=True,
                base_y=640,
                target_x=x,
                scene="绿植",
                target_identity="木色柱前白色花盆绿植",
                clear_leg=True,
                ramp_path="none",
                near_ramp=False,
                aim_x=500,
                evidence="绿植近处",
                instruction="Stop.",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch("live.paired_pose", return_value=self.pose),
            patch.object(c.vision, "match", return_value=([(second, 0.91)], {})),
            patch.object(c.feedback.track, "view", return_value=dict(still=True)),
            patch.object(
                c.vision, "landmark_support", side_effect=[0.985, 0.65, 0.985]
            ),
            patch.object(
                r,
                "ask",
                side_effect=[
                    arrived(first, 520),
                    dict(proximity="near", evidence="白色花盆近处"),
                    arrived(second, 520),
                    arrived(second, 520),
                    arrived(second, 800),
                ],
            ),
        ):
            obs, stamp, r.reference = r.observe(None)
            r.executive.landmark.accept(obs, self.pose, self.gen, self.pic)
            r.j.confirm(first, stamp)
            for expected in (first, second, second):
                new, ts, img = r.observe(None)
                self.assertEqual(new["match"], expected)
                self.assertEqual(
                    bool(r.observation_issue(new, None, ts, img)), expected != first
                )

    def test_wait_for_two_stable_changed_views_preserves_goal(self):
        c, r = self.c, self.r
        c.motor = object()
        self.addCleanup(setattr, c, "motor", None)
        r.j.confirmed = (1, 1)
        with (
            patch("live.time.sleep"),
            patch.object(
                r,
                "frame",
                side_effect=[
                    (1, "A"),
                    (2, "B"),
                    (3, "A"),
                    (4, "B"),
                    (4, "B"),
                    (5, "B"),
                ],
            ) as frame,
            patch("live.different", side_effect=lambda a, b: a != b),
            patch.object(r, "ask") as ask,
            patch.object(r, "emit") as emit,
        ):
            self.assertTrue(r.wait_for_scene("A", "遮挡"))
            self.assertEqual(frame.call_count, 6)
            self.assertEqual(r.j.index, 1)
            self.assertIsNone(r.j.confirmed)
            ask.assert_not_called()
            emit.assert_not_called()
