"""Scripted IMU samples only. No hardware, camera, model or timer threads."""

import math
import unittest
from unittest.mock import patch

from live import Live, Run
from planner import Journey
from trail import Pose
from turns import Turn


class SpinOwnership(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = self.r = c.worker = Run(c)
        r.j = Journey([{"kind": "turn", "goal": "右转", "degrees": -90}], 1)
        self.track = tr = c.feedback.track
        tr.rows.append({"x": 0, "y": 0, "yaw": 0})
        tr.record = {}
        for owner, name in [
            (r, "await_stop"),
            (r, "wait_authorization"),
            (r, "remember"),
            (r, "save_fork"),
            (r, "checkpoint"),
            (c.feedback, "guard"),
            (tr, "ready"),
            (r, "brake"),
        ]:
            self.enterContext(patch.object(owner, name, return_value=True))
        self.enterContext(patch("live.time.sleep"))
        self.frame = self.enterContext(patch.object(r, "frame", return_value=(1, b"jpeg")))
        self.send = self.enterContext(
            patch.object(r, "emit", side_effect=AssertionError("stale request"))
        )

    def test_generation_is_rechecked_before_each_signed_command(self):
        r = self.r

        def read():
            if self.frame.call_count == 2:
                self.track.generation += 1
            return (1, b"jpeg")

        self.frame.side_effect = read
        with self.assertRaisesRegex(RuntimeError, "转向期间里程重置"):
            r.execute_turn()
        self.send.assert_not_called()
        r.brake.assert_called_once()
        r.checkpoint.assert_not_called()

    def test_alignment_cannot_inherit_an_unrelated_paused_spin(self):
        r = self.r
        r.turn = Turn(-90, 0, self.track.generation)
        r.j.current.update(kind="return")
        r.hint_pose = Pose(0, 0, 0)

        def emit(speed, stamp):
            self.assertEqual(speed[:2], [0, 0])
            self.assertGreater(speed[2], 0)
            self.track.rows[-1]["yaw"] = math.radians(20)

        self.send.side_effect = emit
        self.assertTrue(r.execute_turn(20))
        r.brake.assert_called_once()
        self.send.assert_called_once()
        self.assertEqual(r.j.index, 0)
        r.checkpoint.assert_not_called()

    def test_resume_only_remaining_angle_and_wait_for_standstill_before_commit(self):
        r = self.r
        r.turn = Turn(-90, math.radians(-80), self.track.generation, -80)
        self.track.rows[-1]["yaw"] = math.radians(-80)

        def emit(speed, stamp):
            self.assertEqual(speed[:2], [0, 0])
            self.assertLess(speed[2], 0)
            self.track.rows[-1]["yaw"] = math.radians(-90)

        self.send.side_effect = emit
        self.track.ready.side_effect = [True, False]
        with self.assertRaisesRegex(RuntimeError, "转角或停车未确认"):
            r.execute_turn()
        self.send.assert_called_once()
        r.brake.assert_called_once()
        self.assertEqual(r.await_stop.call_count, 2)
        self.assertEqual(r.j.index, 0)
        r.checkpoint.assert_not_called()
