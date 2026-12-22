import time
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Pose


class Recover(unittest.TestCase):
    def setUp(self):
        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = self.r = c.worker = Run(c)
        self.pic = adapters.sample()
        self.a = c.db.save(c.site, "展位", self.pic)
        self.b = c.db.save(c.site, "绿植", self.pic, self.a)
        self.run_id = r.trail.id
        r.j = Journey(
            [
                dict(kind="go", goal="绿植"),
                dict(kind="return", goal="回起点"),
                dict(kind="revisit", goal="绿植"),
            ],
            self.a,
        )
        r.j.confirm(self.b, 1)
        r.j.confirm(self.b, 2)

    def test_restart_preserves_anchors_not_previous_pose_or_permission(self):
        c, r = self.c, self.r
        r.checkpoint()
        r.record("finish", message="停")
        r.flush()
        j = c.db.recovery(c.site, self.run_id)
        self.assertIsNone(j.start)
        self.assertIsNone(j.confirmed)
        self.assertEqual(j.destination(), self.a)
        self.assertEqual(j.current["kind"], "revisit")
        j.index += 1
        self.assertEqual(j.destination(), self.b)
        self.assertFalse(c.authorized)
        with self.assertRaises(ValueError):
            c.db.recovery("other", self.run_id)
        r.j.index = 3
        r.checkpoint()
        r.record("finish", message="done")
        r.flush()
        with self.assertRaises(ValueError):
            c.db.recovery(c.site, self.run_id)

    def test_localization_requires_two_fresh_views_and_new_path_before_motion(self):
        r = self.r
        r.j = Journey([dict(kind="revisit", goal="绿植")], None)
        r.j.saved["绿植"] = self.b
        paths = []

        def response(name, ctx, images):
            paths.append(ctx["waypoints"])
            return dict(
                action="navigate",
                match=self.a,
                scene="展位",
                instruction="go",
                evidence="test",
            )

        with (
            patch("live.paired_pose", return_value=Pose(0, 0, 0)),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch.object(r, "ask", side_effect=response),
            patch.object(r, "segment", side_effect=InterruptedError),
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        self.assertEqual(paths, [[], [], [self.b]])
        self.assertEqual(r.j.start, self.a)

    def test_graph_does_not_lose_destination_or_execute_old_leg_at_intermediate(self):
        r, c = self.r, self.c
        door = c.db.save(c.site, "门", self.pic, self.b)
        r.j = Journey([dict(kind="revisit", goal="门")], self.a)
        r.j.saved["门"] = door
        r.here = self.a
        r.sent = True
        reports = iter([0, self.b, self.b, self.b, door, door])
        commands = []

        def observe(name, ctx, images):
            match = next(reports)
            return dict(
                action="arrived" if match == door else "navigate",
                match=match,
                scene="通道",
                instruction=str(ctx["waypoints"][0]),
                evidence="mock",
            )

        def move(task, instruction):
            commands.append(instruction)
            r.sent = True

        with (
            patch("live.paired_pose", return_value=Pose(0, 0, 0)),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch.object(r, "ask", side_effect=observe),
            patch.object(r, "segment", side_effect=move),
        ):
            result = r.execute()
        self.assertTrue(r.j.done, result)
        self.assertEqual(commands, [str(self.b), str(door)])
        self.assertEqual(len(c.db.view(c.site)["nodes"]), 3)

    def test_known_place_in_plan_needs_verified_matching_name(self):
        c, r = self.c, self.r
        from trail import Trail

        t = Trail()
        for i, node in enumerate([self.a, self.b]):
            t.capture(c.db, c.site, Pose(i, 0, 0), self.pic, "place", node)
        c.db.traversed(c.site, t)
        r.j = None
        r.text = "回到之前那个绿植附近"

        def ask(name, ctx, images):
            self.assertEqual(name, "plan")
            self.assertEqual(ctx["known_places"], [dict(id=self.b, name="绿植")])
            raise InterruptedError

        with (
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(r, "ask", side_effect=ask),
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
