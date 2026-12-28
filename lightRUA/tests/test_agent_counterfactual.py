"""Search coverage and progress from observed poses."""

import unittest
from trail import Pose
import harness


class MeasuredSearch(unittest.TestCase):
    def test_does_not_fabricate_range(self):
        s = harness.SearchProgress()
        for i in range(8):
            self.assertFalse(s.update(i * 0.4, Pose(0.2 * i, 0, 0), False))
        self.assertEqual(s.coverage["state"], "surveying")
        self.assertAlmostEqual(s.coverage["displacement_m"], 1.4)
        self.assertNotIn("distance_m", s.coverage)
        s.update(9, Pose(2, 0, 0), False)
        self.assertEqual(s.coverage["state"], "sampling")
        s.update(9.1, Pose(2, 0, 0), True)
        self.assertEqual(s.coverage["state"], "pixel_seen")

    def test_aggregate_execution_does_not_confuse_seen_with_visit(self):
        a = harness.summary(
            [
                dict(kind="execution_report", report_id="1/1"),
                dict(
                    kind="execution_resolution",
                    status="candidate_seen",
                    report_id="1/1",
                ),
                dict(kind="plan_resumed", report_id="1/1"),
            ]
        )
        self.assertEqual((a["resolved"], a["resumed"], a["commits"]), (1, 1, 0))
