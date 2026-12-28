import time
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Mark, Pose, Trail


class BranchTests(unittest.TestCase):
    def test_rotation_alone_does_not_consume_a_branch(self):
        from exploration import BranchBook

        book = BranchBook()
        mark = Mark(9, Pose(0, 0, 0), 7)
        book.observe(mark, [500, 900])
        book.advance(Pose(0, 0, -0.7))
        self.assertEqual(book.remaining, 2)
        book.advance(Pose(1.5, 0, 0))
        self.assertEqual(book.remaining, 1)
        self.assertTrue(book.repeated(Pose(0, 0, 0), 500))
        self.assertFalse(book.repeated(Pose(0, 0, -0.7), 500))
        self.assertEqual(book.fallback([mark], Pose(2, 0, 0)), mark)
        self.assertIsNone(book.fallback([], Pose(2, 0, 0)))

    def test_confirmed_dead_end_goes_back_to_branch_and_stays_on_task(self):
        self.run_fork(False)

    def test_temporary_fork_can_be_previous_station_without_advancing_goal(self):
        self.run_fork(True)

    def run_fork(self, at_previous):
        from exploration import BranchBook

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        photo = adapters.sample()
        a = c.db.save(c.site, "起点", photo)
        b = c.db.save(c.site, "路口", photo, a)
        r.here = b
        r.j = Journey([dict(kind="go", goal="寻找会议室")], a)
        if at_previous:
            r.j.previous_place = b
        r.executive.enter(0, r.j.current)
        t = r.trail
        for x, node in [(0, a), (2, b), (3, None), (4, None)]:
            t.capture(
                c.db, c.site, Pose(x, 0, 0), photo, "place" if node else "sample", node
            )
        r.executive.branches = BranchBook()
        r.executive.branches.observe(t.points[1], [500, 900])
        r.executive.branches.advance(Pose(4, 0, 0))
        xp = [4]
        sequence = iter(
            [
                "blocked",
                "blocked",
                "navigate",
                "arrived",
                "arrived",
                "help",
                "help",
                "help",
            ]
        )
        seen = []

        def ask(name, ctx, images):
            act = next(sequence)
            seen.append((ctx["current"]["kind"], ctx["destination"]))
            return dict(
                action=act,
                match=b if act == "arrived" else 0,
                scene="路口",
                evidence="复查",
                instruction="Go",
            )

        def segment(*args):
            xp[0] = 2
            r.sent = True

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch(
                "live.paired_pose",
                side_effect=lambda *args: Pose(xp[0], 0, 3.14159 if xp[0] == 4 else 0),
            ),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment", side_effect=segment),
        ):
            result = r.execute()
        self.assertEqual(seen[:3], [("go", None), ("go", None), ("return", b)])
        self.assertEqual(seen[5], ("go", None))
        self.assertIn("未完成", result)
        self.assertEqual(r.j.index, 0)
        self.assertEqual(r.j.start, a)
        self.assertLessEqual(max(m.pose.x for m in t.points), 2)
        self.assertGreater(len(c.db.route(c.site)), len(t.points))

    def test_wrong_pose_cannot_remove_history(self):
        t = Trail()
        t.points = [Mark(i, Pose(i, 0, 0), i + 1) for i in range(5)]
        with self.assertRaises(RuntimeError):
            t.rejoin(t.points[1], Pose(3, 0, 0))
        self.assertEqual(len(t.points), 5)
