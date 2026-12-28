"""Pure approach decisions, no live owner or commanded motion."""

import math
import unittest
from unittest.mock import Mock

from approach_monitor import Cue, Exposure, Target, review_turn
from route_memory import Approach
from trail import Pose


class ApproachMonitor(unittest.TestCase):
    def setUp(self):
        self.pose = Pose(0, 0, 0)
        self.frame = Exposure(2, 4, 1, b"x", ((2, 4, 1, self.pose, b"x"),))
        self.log = Mock()

    def test_only_matching_frame_can_reacquire(self):
        seed = Mock()
        for key in ({"stamp": 2}, {"step": 3}, {"generation": 1}):
            self.assertIsNone(self.frame._replace(**key).reacquire(seed, None, None))
        self.frame.reacquire(seed, None, None)
        seed.acquire.assert_called_once_with((2, 4), self.pose, b"x")

    def test_flow_can_aim_before_motion_but_only_proposes_boundary_after(self):
        flow = Mock(lost=False, near=True, count=4, stamp=0.7)
        flow.update.return_value = 230
        for sent in (False, True):
            cue = self.frame.update(
                None, flow, self.pose, None, sent=sent, checked=False, record=self.log
            )
            self.assertEqual(cue, Cue(230, "box_flow" if sent else None))

    def test_last_bearing_is_not_an_arrival(self):
        growth = Mock(lost=False, count=9, stamp=0.7)
        growth.update.side_effect = lambda *a, **k: setattr(growth, "lost", True)
        growth.lost_bearing.return_value = self.pose, 0.4
        cue = self.frame.update(
            growth, None, self.pose, None, sent=True, checked=False, record=self.log
        )
        self.assertEqual(cue, Cue(lost=(self.pose, 0.4)))

    def test_stale_ray_is_not_replaced_by_map_watch(self):
        watch = Approach((2, 2), self.pose)
        edge = 2, 4, self.pose, math.radians(-20)

        def review(owner, still):
            return review_turn(owner, self.pose, edge, watch, still, self.log)

        self.assertIsNone(review((2, 5), True))
        self.assertIsNone(review((2, 4), False))
        self.assertEqual(review((2, 4), True), -20)
        self.assertEqual(
            review_turn((2, 4), self.pose, None, watch, True, self.log), 45
        )

    def test_deferred_observation_cannot_drift_before_authorization(self):
        obs = {"target_x": 100, "box": [10, 50, 120, 180]}
        image = b"rgb"
        pending = Target(1, 4, "door").defer(image, obs)
        obs["box"].clear()
        self.assertIs(pending[2], image)
        self.assertEqual(pending[3]["box"], [10, 50, 120, 180])
