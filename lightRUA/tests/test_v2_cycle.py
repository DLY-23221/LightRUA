import time
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Guide, Mark, Pose


class Cycle(unittest.TestCase):
    def setUp(self):
        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        c.use_lotis = False
        self.pic = adapters.sample()
        self.r = c.worker = Run(c)

    def test_two_way_stores_pruned_sequence_except_dead_end(self):
        c, r = self.c, self.r
        a, b = [c.db.save(c.site, name, self.pic) for name in "AB"]
        t = r.trail
        t.capture(c.db, c.site, Pose(0, 0, 0), self.pic, "place", a)
        t.capture(c.db, c.site, Pose(0, 1, 1), self.pic)
        abandoned = t.points[-1].id
        t.rejoin(t.points[0], Pose(0, 0, 0))
        t.capture(c.db, c.site, Pose(1, 0, 0), self.pic)
        t.capture(c.db, c.site, Pose(2, 0, 0), self.pic, "place", b)
        c.db.traversed(c.site, t)
        frames = c.db.edge_sequence(c.site, a, b)
        self.assertEqual(frames, [m.id for m in t.points])
        self.assertNotIn(abandoned, frames)
        self.assertFalse(c.db.edge_sequence(c.site, b, a))

    def test_see_person_after_moving_and_switch_preserves_last_reliable_position(self):
        c, r = self.c, self.r
        r.person = c.first = dict(
            goal="灰衣", last=c.db.save(c.site, "观察点", self.pic)
        )
        a = r.here = r.person["last"]
        r.sent = True
        with patch("live.paired_pose", return_value=Pose(2, 1, 0)):
            r.track_sighting(1, self.pic)
        c.finish("切换到红衣")
        self.assertNotEqual(c.first["last"], a)
        self.assertEqual(c.first["goal"], "灰衣")
        self.assertEqual(c.db.path(c.site, a, c.first["last"]), [c.first["last"]])
        self.assertFalse(c.db.db.execute("select count(*) from run_rgb").fetchone()[0])

    def test_explore_approach_return_and_revisit_without_second_exploration(self):
        c, r = self.c, self.r
        r.j = Journey(
            [
                dict(kind=k, goal=g)
                for k, g in [
                    ("go", "找到会议室"),
                    ("return", "回起点"),
                    ("revisit", "会议室"),
                ]
            ],
            None,
        )
        pos = [0]
        paths = []

        def ask(name, ctx, images):
            if name == "inspect_arrival":
                return dict(proximity="near",evidence="已在会议室门口")
            dest = ctx["destination"]
            at_goal = pos[0] == (0 if r.j.index == 1 else 2)
            return dict(
                action="arrived" if at_goal else "navigate",
                match=dest if dest and at_goal else 0,
                scene="展厅",
                instruction="Walk straight ahead",
                evidence="mock",
                **(
                    {}
                    if dest
                    else dict(
                        aim_x=500,
                        clear_leg=True,
                        near_ramp=False,
                        target_visible=pos[0] > 0,
                    )
                ),
            )

        def move(*args):
            g = r.trail.active
            paths.append((r.executive.mode, g and g.forward))
            r.remember(*r.frame())
            pos[0] += -1 if r.j.index == 1 else 1
            r.sent = True
            r.remember(*r.frame())
            self.assertIn(pos[0], range(3))

        with (
            patch.object(c.feedback.track, "view", return_value={"still": True}),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch(
                "live.paired_pose",
                side_effect=lambda *args: Pose(
                    pos[0], 0, 3.14159 if r.j.index == 1 else 0
                ),
            ),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment", side_effect=move),
        ):
            result = r.execute()
        self.assertTrue(r.j.done, result)
        self.assertEqual(
            paths,
            [
                ("Explore", None),
                ("Navigate", None),
                ("Route Follow", False),
                ("Route Follow", False),
                ("Route Follow", True),
                ("Route Follow", True),
            ],
        )
        self.assertEqual(r.here, r.j.saved["找到会议室"])
        self.assertNotEqual(r.here, r.j.start)

    def test_reconnect_only_to_same_straight_segment(self):
        g = Guide([Mark(i, Pose(i, 0, 0), None) for i in range(7)])
        self.assertIsNone(g.reconnect(Pose(3.3, 2, 0)))
        self.assertIsNone(g.reconnect(Pose(3.3, 0, 3.14)))
        self.assertEqual(g.reconnect(Pose(3.3, 0.22, 0)), 4)
        self.assertEqual(g.cursor, 1)
        g.path[2] = Mark(2, Pose(2, 0, 0), 4)
        self.assertIsNone(g.reconnect(Pose(3.3, 0.22, 0)))

    def test_refresh_callback_requires_two_verdicts_and_no_motion(self):
        c, r = self.c, self.r
        marks = [
            Mark(
                c.db.add_frame(c.site, "old", Pose(i, 0, 0), "sample", None, self.pic),
                Pose(i, 0, 0),
                None,
            )
            for i in range(7)
        ]
        g = r.trail.active = Guide(marks)
        here = Pose(3.3, 0.2, 0)
        with (
            patch("live.paired_pose", return_value=here),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch.object(
                r,
                "ask",
                side_effect=[
                    {"same_leg": True},
                    {"same_leg": False},
                    {"same_leg": True},
                    {"same_leg": True},
                ],
            ),
        ):
            with self.assertRaises(RuntimeError):
                r.reconnect_route(g, 4, here, c.feedback.track.generation, 0, self.pic)
            self.assertEqual(g.cursor, 1)
            r.reconnect_route(g, 4, here, c.feedback.track.generation, 0, self.pic)
            self.assertEqual(g.cursor, 4)
            self.assertFalse(r.sent)

    def test_tracking_scan_is_measured_and_bounded(self):
        r = self.r
        r.j = Journey([dict(kind="recall", goal="灰衣")], None)
        r.search_phase = "A"
        r.person = dict(goal="灰衣", last=9)
        with (
            patch.object(r, "frame", return_value=(3, self.pic)),
            patch("live.paired_pose", return_value=Pose(0, 0, 0)),
            patch.object(r, "execute_turn", return_value=True) as turn,
            patch.object(r, "wait_authorization", side_effect=AssertionError),
        ):
            for i in range(9):
                r.follow(dict(action="absent"), self.pic)
            self.assertEqual([call.args[0] for call in turn.call_args_list], [45] * 8)
            self.assertEqual(r.search_phase, "B")

    def test_single_goal_search_classification_survives_rephrasing(self):
        r = self.r
        r.text = "请帮忙找个会议室，回来再去一次"
        turns = []

        def ask(name, ctx, images):
            if name == "plan":
                return dict(
                    steps=[
                        dict(kind="go", goal="会议室"),
                        dict(kind="return", goal="起点"),
                        dict(kind="revisit", goal="会议室"),
                    ]
                )
            turns.append(ctx["execution"]["mode"])
            raise InterruptedError

        with (
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        self.assertEqual(turns, ["Explore"])
