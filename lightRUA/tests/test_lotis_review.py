import unittest
from types import SimpleNamespace

from planner import Places
from replay_route import Frame
from trail import Pose


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.path = [
            Frame(1, Pose(2, 0, 0), 1, b""),
            Frame(2, Pose(-2, 0, 0), None, b""),
        ]
        self.query = Frame(3, Pose(0, 0, 0), None, b"")
        self.output = SimpleNamespace(
            coords=[[-0.5, 0.3], [0.25, -0.2]], visibility=[0.8, 0.99]
        )

    def test_visible_points_keep_reference_ids_even_for_wrong_direction(self):
        from replay_route import projections

        points = projections(self.path, self.query, self.output)
        self.assertEqual([p["id"] for p in points], [1, 2])
        self.assertEqual((points[0]["x"], points[0]["y"]), (0.65, 0.25))
        self.assertFalse(points[0]["behind"])
        self.assertTrue(points[1]["behind"])

    def test_no_visible_reference_and_no_invalid_numbers(self):
        from replay_route import projections

        self.output.visibility = [0.5, 0.25]
        self.assertEqual(projections(self.path, self.query, self.output), [])
        self.output.visibility = [float("nan"), 0.75]
        with self.assertRaises(ValueError):
            projections(self.path, self.query, self.output)

    def test_review_expired_on_route_change_or_site_clear(self):
        db = Places(":memory:")
        self.addCleanup(db.close)
        for f in self.path + [self.query]:
            db.add_frame("A", "abc", f.pose, "sample", None, b"")
        report = {"through": 2, "ids": [1, 2, 3], "frames": {}}
        db.save_review("A", "abc", report)
        self.assertEqual(db.route("A", "abc")[0]["review"], report)
        self.assertEqual(db.route("A")[0]["run"], "abc")
        self.assertFalse(db.route("B", "abc"))
        db.add_frame("A", "abc", self.query.pose, "back", None, b"")
        self.assertIsNone(db.route("A")[0].get("review"))
        with self.assertRaises(ValueError):
            db.save_review("A", "abc", report)
        db.clear("A")
        self.assertEqual(
            db.db.execute("SELECT count(*) FROM route_reviews").fetchone()[0], 0
        )
