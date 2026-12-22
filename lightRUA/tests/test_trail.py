import math
import tempfile
import unittest
from pathlib import Path

import adapters
from planner import Places
from trail import Pose, Trail

image = adapters.sample()


def pose(x, y=0, degrees=0):
    return Pose(x, y, math.radians(degrees))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "test.db"
        self.db = Places(self.path)
        self.addCleanup(self.db.close)
        self.t = Trail()

    def save(self, p, kind="sample", node=None):
        return self.t.capture(self.db, "展厅", p, image, kind, node)

    def route(self):
        self.save(pose(0), "start", 15)
        self.save(pose(1))
        self.save(pose(2), "place", 16)
        self.save(pose(2, 0, -90), "turn")
        self.save(pose(2, -1, -90))
        self.save(pose(2, -2, -90), "place", 17)

    def test_persist_isolate_clear(self):
        self.route()
        with_db = Places(self.path)
        self.addCleanup(with_db.close)
        frames = with_db.route("展厅")
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[-1]["yaw"], -90)
        self.assertTrue(with_db.keyframe("展厅", frames[-1]["id"]))
        self.assertIsNone(with_db.keyframe("其他", frames[-1]["id"]))
        self.assertFalse(with_db.route("其他"))
        self.db.clear("展厅")
        self.assertFalse(with_db.route("展厅"))
        self.assertIsNone(with_db.keyframe("展厅", frames[0]["id"]))

    def test_skip_near_duplicate_but_keep_heading_change(self):
        self.save(pose(0, 0, 179), "start", 1)
        self.save(pose(0.05, 0, -179))
        self.save(pose(0.1, 0, -126))
        self.assertEqual(len(self.db.route("展厅")), 2)

    def test_reverse_with_corner_and_no_shortcut(self):
        self.route()
        self.db.link("展厅", 17, 15)
        guide = self.t.guide(15, first=True)
        self.assertEqual(guide.nodes(), [16, 15])
        info = guide.hint(pose(2, -2, -90))
        self.assertAlmostEqual(abs(info["turn_deg"]), 180)
        self.assertFalse(info["near"])
        self.assertTrue(guide.reached(pose(2, -0.1, 90)))
        info = guide.hint(pose(2, -0.1, 90))
        self.assertAlmostEqual(info["turn_deg"], 90, delta=5)
        self.assertEqual(guide.nodes(), [15])
        self.assertFalse(info["near"])
        info = guide.hint(pose(0.1, 0, 180))
        self.assertTrue(info["near"])
        self.assertEqual(abs(info["turn_deg"]), 180)

    def test_no_other_run_or_other_destination(self):
        self.route()
        self.assertIsNone(Trail().guide(15))
        self.assertIsNone(self.t.guide(500))

    def test_no_progress_by_crossing_final_near_earlier_leg(self):
        self.route()
        guide = self.t.guide(15, first=True)
        self.assertFalse(guide.hint(pose(0.1))["near"])
        self.assertEqual(guide.nodes()[0], 16)

    def test_prefer_actual_direction_to_unverified_shortcut(self):
        a = self.db.save("展厅", "展位", image)
        b = self.db.save("展厅", "椅子", image, a)
        c = self.db.save("展厅", "纸箱", image, b)
        self.db.link("展厅", c, a)
        self.assertEqual(self.db.path("展厅", a, c), [b, c])

    def test_new_route_replaces_view_but_not_other_site(self):
        self.route()
        other = Trail()
        other.capture(self.db, "教室", pose(4), image, "start", 22)
        other.capture(self.db, "展厅", pose(4), image, "start", 21)
        self.assertEqual([f["node"] for f in self.db.route("展厅")], [21])
        self.db.clear("展厅")
        self.assertEqual(self.db.route("教室")[0]["node"], 22)

    def test_resume_requires_same_odometry_reference(self):
        self.t.bind(17)
        self.t.bind(17)
        with self.assertRaises(RuntimeError):
            self.t.bind(18)

    def test_spatial_gate_and_pose_pairing(self):
        from live import Live, Run
        from trail import paired_pose

        c = Live(":memory:")
        self.addCleanup(c.close)
        r = Run(c)
        r.hint = dict(near=False, turn_deg=179)
        for a in ("arrived", "navigate", "align"):
            self.assertTrue(r.observation_issue(dict(action=a, match=15), 15, 1, image))
        track = c.feedback.track
        track.rows.append(dict(x=4, y=2, yaw=0, t=1))
        self.assertIsNone(paired_pose(track, 1.4))
        self.assertEqual(paired_pose(track, 1.05), Pose(4, 2, 0))

    def test_visual_fallback_is_local_and_ranked(self):
        import io

        from PIL import Image

        from local_vision import Retriever

        buf = io.BytesIO()
        Image.new("RGB", (256, 256), "green").save(buf, "JPEG")
        model = Retriever(None)
        self.assertEqual(model.rank(image, [(2, buf.getvalue()), (7, image)])[0][0], 7)
        model.reset()
        self.assertFalse(model.cache)
