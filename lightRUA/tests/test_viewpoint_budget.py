"""Exercise memory-directed observations using simulated odometry and the real tool adapter."""

import math
import unittest
from unittest.mock import patch

from trail import Pose


class LookBudget(unittest.TestCase):
    def setUp(self):
        import test_recovery_plan

        f = self.f = test_recovery_plan.Recovery()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.r = f.r

    def look(self, x, yaw, angle, *, success=True, registered=False):
        r, f = self.r, self.f
        f.x, f.yaw = x, math.radians(yaw)
        stamp, jpeg = f.frame()
        with (
            patch.object(
                r, "look_direction", return_value=None if registered else (angle, "map")
            ),
            patch.object(
                r.c.db.store,
                "view_candidates",
                return_value=[
                    dict(source="registered_view", bearing_deg=angle, observations=1)
                ],
            ),
            patch.object(r, "frame", side_effect=f.frame),
            patch.object(
                r, "execute_turn", side_effect=f.turn if success else lambda _: None
            ),
            patch.object(
                r, "segment", side_effect=AssertionError("unexpected translation")
            ),
        ):
            return r.look_from_memory(dict(target_visible=False), stamp, jpeg)

    def test_a_new_station_can_use_its_own_observations_and_revisiting_does_not_reset(
        self,
    ):
        self.assertTrue(self.look(0.49, 0, 25))
        self.assertTrue(self.look(0.51, 25, 25))
        self.assertFalse(self.look(0.5, 50, -38))
        self.assertTrue(self.look(2, 0, -20))
        self.assertTrue(self.look(2, -20, -20))
        self.assertFalse(self.look(0.51, 180, -35))
        self.assertFalse(self.look(2, 135, -35))
        self.assertEqual(self.f.actions, ["turn"] * 4)

    def test_different_registered_views_do_not_mask_each_other(self):
        self.assertTrue(self.look(1, 0, 22, registered=True))
        self.assertTrue(self.look(2, -20, -17, registered=True))
        self.assertTrue(self.look(1, 22, 32, registered=True))
        self.assertFalse(self.look(1, 54, 19, registered=True))

    def test_previously_centered_bearing_is_not_new_after_revisiting(self):
        self.assertTrue(self.look(1, 170, 25))
        self.assertTrue(self.look(3, 0, 20))
        self.assertFalse(self.look(1, -140, -23))
        self.assertTrue(self.look(1, -140, 20))
        self.assertEqual(self.f.actions, ["turn"] * 3)

    def test_declined_action_does_not_consume_attempts(self):
        self.look(1, 0, 20, success=False)
        self.assertTrue(self.look(1, 0, 20))
        self.assertTrue(self.look(1, 20, 20))
        self.assertFalse(self.look(1, 40, 15))

    def test_visit_count_and_logged_origin_survive_a_return(self):
        self.assertTrue(self.look(1, 0, 20))
        self.assertTrue(self.look(1, 20, 20))
        ex = self.r.executive
        epoch = self.f.c.feedback.track.generation
        ex.visit(Pose(3, 0, 1.0), epoch)
        self.assertEqual(ex.look_attempts, 0)
        ex.visit(Pose(1, 0, -1.0), epoch)
        self.assertEqual(ex.look_attempts, 2)
        turns = [e for e in self.r.pending if e["kind"] == "look_turn"]
        self.assertEqual([e["attempt_at_view"] for e in turns], [1, 2])
        self.assertEqual(turns[0]["position"]["x"], 1)
        ex.visit(Pose(1, 0, 0), epoch + 1)
        self.assertEqual(ex.look_attempts, 0)

    def test_new_goal_and_odometry_session_do_not_inherit_suppression(self):
        self.assertTrue(self.look(1, 0, 20))
        self.assertTrue(self.look(1, 20, 20))
        ex = self.r.executive
        epoch = self.f.c.feedback.track.generation
        pose = Pose(1, 0, 0)
        self.assertFalse(ex.can_look(pose, epoch, 20))
        self.assertTrue(ex.can_look(pose, epoch + 1, 20))
        ex.enter(2, dict(kind="go", goal="next"))
        self.assertTrue(ex.can_look(pose, epoch, 20))
