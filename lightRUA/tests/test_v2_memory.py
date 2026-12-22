import tempfile
import unittest
from pathlib import Path

import adapters
from course import StraightCourse
from local_vision import Retriever
from planner import Places
from trail import Pose, Trail


class Memory(unittest.TestCase):
    def test_reopen_gallery_preserves_multiple_views_but_not_unverified_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local.db"
            db = Places(path)
            a = db.save("hall", "plant", adapters.sample())
            b = db.save("hall", "exit", adapters.sample())
            db.add_frame("hall", "run", Pose(0, 0, 1), "place", a, b"new")
            db.add_frame("hall", "run", Pose(0, 0, 2), "sample", a, b"bad")
            db.add_frame("other", "run", Pose(0, 0, 2), "place", a, b"leak")
            db.close()
            db = Places(path)
            self.addCleanup(db.close)
            gallery = db.gallery("hall")
            self.assertEqual([k for k, pic in gallery if pic == b"new"], [a])
            self.assertEqual(len(gallery), 3)
            self.assertIn((b, db.photo("hall", b)), gallery)
            db.clear("hall")
            self.assertEqual(db.gallery("hall"), [])

    def test_same_place_cannot_fill_every_candidate_slot(self):
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (20, 20), "red").save(buf, "JPEG")
        red = buf.getvalue()
        photo = adapters.sample()
        ranked, refs = Retriever(None).match(photo, [(1, red), (1, photo), (2, red)])
        self.assertEqual([item[0] for item in ranked], [1, 2])
        self.assertEqual(refs[1], photo)

    def test_path_prefers_measured_segments_over_an_unsubstantiated_shortcut(self):
        db = Places(":memory:")
        self.addCleanup(db.close)
        image = adapters.sample()
        a, b, c = [db.save("s", str(x), image) for x in range(3)]
        db.link("s", a, c)
        for left, right in [(a, b), (b, c)]:
            t = Trail()
            for x, node in enumerate((left, right)):
                t.capture(db, "s", Pose(x, 0, 0), image, "place", node)
            db.traversed("s", t)
        self.assertEqual(db.path("s", a, c), [b, c])
        db.block("s", b, c, t.id)
        self.assertEqual(db.path("s", a, c), [c])
        self.assertEqual(db.path("s", b, c, excluded=[(a, c)]), [])

    def test_arc_control_uses_measured_yaw_between_model_frames(self):
        path = [[i * 0.15, 0.019 * i * i / 5, 0.035 * i] for i in range(1, 11)]
        p = dict(waypoints=path, stop=False, speed=[0.45, 0, 0])
        co = StraightCourse()
        self.assertGreater(co.command(p, dict(x=0, y=0, yaw=0))[2], 0)
        self.assertLess(co.command(p, dict(x=0.1, y=0.05, yaw=0.3))[2], 0)

    def test_free_navigation_tracks_only_forward_prediction_and_keeps_original_pace(
        self,
    ):
        from course import LocalCourse

        row = dict(x=0, y=0, yaw=0)
        pred = dict(
            stop=False,
            speed=[0.36, 0.03, 0.09],
            waypoints=[[0.12 * i, 0.01 * i, 0.03 * i] for i in range(1, 11)],
        )
        co = LocalCourse()
        self.assertEqual(co.command(pred, row), pred["speed"])
        self.assertTrue(co.refresh)
        changed = co.command(pred, dict(row, x=0.05, y=0.04, yaw=0.3))
        self.assertLess(changed[2], 0)
        self.assertEqual(changed[:2], pred["speed"][:2])
        pivot = dict(
            pred, speed=[0, 0, 0.9], waypoints=[[0, 0, 0.3 * i] for i in range(1, 11)]
        )
        self.assertEqual(co.command(pivot, row), pivot["speed"])
        self.assertFalse(co.refresh)
        self.assertEqual(co.command(dict(pred, stop=True), row), [0, 0, 0])

    def test_tracking_records_whole_horizon_without_images(self):
        from unittest.mock import patch

        from streams import Navigator

        nav = Navigator.__new__(Navigator)
        nav.seq = 0
        nav.task = "tracking"
        nav.horizon = 10
        nav.dt = 0.1
        points = [[0.15 * i, 0, 0] for i in range(1, 11)]
        result = dict(seq=0, stop=False, visible=True, actions=dict(actions=points))
        with patch.object(nav, "call", return_value=result):
            data = nav.step(b"private", "follow")
        self.assertEqual(data["waypoints"], points)
        self.assertEqual(data["speed"], [0.45, 0, 0])
