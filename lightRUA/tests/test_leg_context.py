import unittest

import adapters
from live import LegContext
from trail import Pose


class LegContextTests(unittest.TestCase):
    def test_only_same_continuous_stationary_landmark(self):
        pic = adapters.sample()
        a = Pose(0, 0, 0)
        key = (1, 4, "fire", "walk")
        c = LegContext(key, a, [(i / 10, pic) for i in range(25)])
        self.assertEqual(len(c.seed(key, a, 17, pic)), 16)
        for k in [
            (2, 4, "fire", "walk"),
            (1, 5, "fire", "walk"),
            (1, 4, "door", "walk"),
            (1, 4, "fire", "turn"),
        ]:
            self.assertFalse(c.seed(k, a, 17, pic))
        for pose in (Pose(0.4, 0, 0), Pose(0, 0, 0.6)):
            self.assertFalse(c.seed(key, pose, 17, pic))
        self.assertFalse(c.seed(key, a, 100, pic))
        self.assertFalse(c.seed(key, a, 2, pic))
        self.assertFalse(LegContext(key, a, [(1, pic)]).seed(key, a, 10, pic))

    def test_seed_uses_live_jpeg_not_archive_thumbnail(self):
        from io import BytesIO

        from PIL import Image

        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = Run(c)
        r.watch_visual = True
        raw = BytesIO()
        Image.new("RGB", (1920, 1080)).save(raw, "JPEG")
        pic = raw.getvalue()
        for i in range(16):
            r.sample_image(i, pic, "vlnce")
        a = Pose(0, 0, 0)
        key = (1, 2, "plant", "walk")
        archive = r.pending_rgb[-1][-1]
        self.assertEqual(Image.open(BytesIO(archive)).size, (384, 216))
        seed = LegContext(key, a, r.leg_frames).seed(key, a, 30, pic)
        self.assertEqual(
            [Image.open(BytesIO(p)).size for t, p in seed], [(1920, 1080)] * 16
        )
        self.assertFalse(LegContext(key, a, r.leg_frames).seed(key, a, 30, archive))


class SessionTests(unittest.TestCase):
    def setUp(self):
        import time
        from unittest.mock import MagicMock, patch

        from live import Live, Run
        from planner import Journey

        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = Run(c)
        r.j = Journey([dict(kind="go", goal="绿植立柱")], None)
        r.executive.enter(0, r.j.current)
        r.visual_leg = True
        self.pic = pic = adapters.sample()
        r.executive.landmark.identity = "白色花盆的绿植立柱"
        r.executive.landmark.photo = pic
        c.feedback.track.rows.append(dict(t=time.monotonic(), x=1, y=0, yaw=0))
        self.nav = nav = MagicMock()
        nav.alive = True
        nav.seq = 0
        self.pred = dict(
            stop=False,
            speed=[0.4, 0, 0],
            waypoints=[[i * 0.13, 0, 0] for i in range(1, 11)],
        )

        def step(image, instruction):
            nav.seq += 1
            return self.pred

        nav.step.side_effect = step

        def emit(*args, path=None):
            r.sent = True
            r.route_hit = True

        self.cmd = self.enterContext(patch.object(r, "emit", side_effect=emit))
        self.open = self.enterContext(patch.object(c.engines, "open", return_value=nav))
        self.enterContext(patch.object(r, "wait_authorization"))
        self.enterContext(
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic))
        )

    def test_same_goal_changed_english_keeps_session_and_first_fresh_prediction(self):
        r = self.r
        r.segment(
            "vlnce",
            "Walk toward the green plant column beside the wooden pillar and stop.",
        )
        self.assertEqual(self.nav.seq, 3)
        self.nav.close.assert_not_called()
        self.assertIsNone(r.plan)
        r.sent = False
        r.segment(
            "vlnce",
            "Walk to the open space in front of the green plant column and stop.",
        )
        self.assertEqual(self.open.call_count, 1)
        self.assertEqual(self.nav.seq, 4)
        self.assertEqual(self.cmd.call_count, 2)
        self.assertIn("open space", self.nav.step.call_args.args[1])
        self.assertTrue(
            any(
                e["kind"] == "leg_context" and e["reused"]
                for e in r.c.db.events(r.site, r.trail.id)
            )
        )
        r.close_continuation()
        self.nav.close.assert_called_once()

    def test_change_goal_or_pose_drops_socket(self):
        r = self.r
        r.segment("vlnce", "Go")
        self.c.feedback.track.rows[-1]["yaw"] = 0.6
        r.sent = False
        r.segment("vlnce", "Go")
        self.nav.close.assert_called_once()
        self.assertEqual(self.open.call_count, 2)
        r.executive.landmark.identity = "red extinguisher"
        r.segment("vlnce", "Go")
        self.assertEqual(self.open.call_count, 3)
        r.close_continuation()

    def test_stop_in_reused_session_never_replays_last_speed(self):
        r = self.r
        r.segment("vlnce", "Go")
        r.sent = False
        self.pred.update(stop=True, speed=[0, 0, 0])
        r.segment("vlnce", "Go")
        self.assertEqual(self.open.call_count, 1)
        self.nav.close.assert_called_once()
        self.assertEqual(self.cmd.call_count, 1)
        self.assertIsNone(r.continuation)

    def test_resume_compares_two_stationary_images(self):
        import io

        from PIL import Image

        from live import different

        buf = io.BytesIO()
        Image.new("RGB", Image.open(io.BytesIO(self.pic)).size, "black").save(
            buf, "JPEG"
        )
        self.assertTrue(different(self.pic, buf.getvalue()))
        p = Pose(0, 0, 0)
        ctx = LegContext(1, p, [(i, self.pic) for i in range(12)])
        ctx.stationary = (12, buf.getvalue())
        self.assertTrue(ctx.seed(1, p, 15, buf.getvalue()))
        self.assertFalse(ctx.seed(1, p, 15, self.pic))

    def test_transient_pivot_at_launch_does_not_repeat_full_spin(self):
        from course import LocalCourse

        path = [
            [0.003, -0.003, 0.316],
            [0.143, 0.049, 0.335],
            [0.286, 0.093, 0.263],
            [0.434, 0.125, 0.143],
            [0.584, 0.136, -0.008],
            [0.733, 0.124, -0.17],
            [0.878, 0.085, -0.385],
            [1.01, 0.022, -0.45],
            [1.15, -0.046, -0.493],
            [1.278, -0.119, -0.52],
        ]
        for sign in (1, -1):
            pred = dict(
                stop=False,
                speed=[0.0099, -0.0095 * sign, 0.9477 * sign],
                waypoints=[[x, y * sign, h * sign] for x, y, h in path],
            )
            course = LocalCourse()
            row = dict(x=0, y=0, yaw=0)
            for _ in range(3):
                x, y, w = course.command(pred, row)
                self.assertEqual([x, y], pred["speed"][:2])
                self.assertTrue(0 <= w * sign < 0.3)
                row["yaw"] += w * 0.45
            self.assertLess(abs(row["yaw"]), 0.25)
            # A committed turn and a genuine later bend keep their original twist.
            turn = dict(pred, waypoints=[[0, 0, i * 0.31 * sign] for i in range(1, 11)])
            self.assertEqual(course.command(turn, row), turn["speed"])
            self.assertEqual(course.command(pred, dict(row, x=0.55)), pred["speed"])

    def test_delayed_pivot_during_first_steps(self):
        from course import LocalCourse

        course = LocalCourse()
        row = dict(x=0, y=0, yaw=0)
        course.command(self.pred, row)
        course.command(self.pred, dict(row, x=0.18))
        pivot = dict(
            stop=False,
            speed=[0.0065, -0.0002, 0.9355],
            waypoints=[
                [0, 0, 0.31],
                [0.14, 0.05, 0.26],
                [0.29, 0.08, 0.15],
                [0.44, 0.09, 0.02],
                [0.59, 0.09, -0.1],
                [0.74, 0.06, -0.19],
                [0.88, 0.03, -0.23],
                [1.02, 0, -0.24],
                [1.17, -0.04, -0.24],
                [1.31, -0.07, -0.24],
            ],
        )
        self.assertLess(abs(course.command(pivot, dict(row, x=0.36))[-1]), 0.1)
        self.assertEqual(course.command(pivot, dict(row, x=0.9)), pivot["speed"])
        self.assertEqual(course.command(pivot, row), pivot["speed"])

    def test_broken_socket_rebuilds_images_only(self):
        r = self.r
        from unittest.mock import MagicMock

        r.segment("vlnce", "Go")
        ctx = r.continuation
        ctx.frames = ctx.frames * 4
        self.nav.alive = False
        fresh = MagicMock(seq=0, alive=True)
        self.open.return_value = fresh
        fresh.step.return_value = self.pred
        r.sent = False
        r.segment("vlnce", "Continue")
        self.assertEqual(self.open.call_count, 2)
        self.nav.close.assert_called_once()
        self.assertEqual(
            [c.args[1] for c in fresh.step.call_args_list], [""] * 12 + ["Continue"]
        )
        self.assertEqual(self.cmd.call_count, 2)
        r.close_continuation()
        fresh.close.assert_called_once()
