import unittest
from planner import Journey, local_plan
from turns import compile_turns

ROUTE = "走到绿植立柱的绿植跟前，然后走向右前方红色灭火器跟前，然后直接返回起点，然后走回之前走到的灭火器跟前，然后再次回到起点并以初始朝向停下"


class References(unittest.TestCase):
    def test_legacy_checkpoint(self):
        j = Journey([dict(kind="revisit", goal="之前走到的红色灭火器跟前")], None)
        j.saved = {
            "走到绿植立柱的绿植跟前": 127,
            "走向右前方红色灭火器跟前": 128,
            "重访原起点 · 地点 126": 126,
        }
        self.assertEqual(j.destination(), 128)

    def test_distinct_instances(self):
        j = Journey([dict(kind="revisit", goal="之前走到的椅子")], None)
        j.saved = {"走到东侧椅子": 1, "走到西侧椅子": 2}
        self.assertIsNone(j.destination())

    def test_bind_before_return(self):
        j = Journey(
            [
                dict(kind="go", goal="前往白门旁的红色灭火器"),
                dict(kind="return", goal="返回起点"),
                dict(kind="revisit", goal="灭火器"),
            ],
            1,
        )
        for n in (2, 1):
            self.assertFalse(j.confirm(n, 1))
            self.assertTrue(j.confirm(n, 2))
        j.saved["另一个灭火器"] = 3
        self.assertEqual(j.destination(), 2)


class Plans(unittest.TestCase):
    def test_plans(self):
        for text, expected in [
            (ROUTE, "go go return revisit return face"),
            (
                "去绿植，再去白色大门旁边的灭火器，然后回来，再去一次灭火器，再回来并恢复初始朝向。",
                "go go return revisit return face",
            ),
            (
                "去寻找一间会议室，找到后返回起点，再去一次刚才找到的会议室。",
                "go return revisit",
            ),
        ]:
            with self.subTest(text=text):
                steps = local_plan(text)
                self.assertIsNotNone(steps)
                self.assertEqual(
                    [x["kind"] for x in compile_turns(text, steps)], expected.split()
                )

    def test_skill_plan(self):
        from task_graph import solve

        self.assertEqual(
            solve({"located", "known"}, "visited"),
            ["route_follow", "observe_scene", "navigate"],
        )
        self.assertEqual(solve({"visible"}, "visited"), ["navigate"])
        self.assertIsNone(solve({"known"}, "visited", available={"navigate"}))


class Tree(unittest.TestCase):
    def test_choices(self):
        from skill_tree import SkillTree

        a, b = SkillTree(), SkillTree()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        self.assertEqual(a.choose(1, route=True, visible=True), "route_follow")
        self.assertEqual(b.choose(1, visible=False), "explore")
        self.assertEqual(a.board.choice, "route_follow")
        self.assertEqual(
            a.choose(1, recovery=["retreat", "scan_left"], allowed=["scan_left"]),
            "scan_left",
        )
        self.assertIsNone(a.choose(1, recovery=["retreat"], allowed=[]))
        self.assertEqual(a.choose(2, visible=True), "navigate")


class Memory(unittest.TestCase):
    def test_memory(self):
        from planner import Places
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            p = Places(tmp + "/places.db")
            db = p.db
            goal = "走向右前方红色灭火器跟前"
            for site, run, x, node in [
                ("a", "one", 0, 1),
                ("a", "two", 0, 2),
                ("a", "three", 5, 3),
                ("b", "four", 0, 4),
            ]:
                if site == "a" and run != "one":
                    db.execute(
                        "insert into map_registration values(?,?,?,?,?,?,?)",
                        (site, run, "one", 0, 0, 0, "[]"),
                    )
                db.executemany(
                    "insert into map_rays values(?,?,?,?,?,?,?,?)",
                    [
                        (site, run, 0, goal, 1, x, 0, 0),
                        (site, run, 0, goal, 2, x, 2, -0.785398),
                    ],
                )
                p.append_events(
                    site,
                    run,
                    [
                        dict(
                            kind="verified",
                            node=node,
                            goal=goal,
                            step=0,
                            task_kind="go",
                        )
                    ],
                )
            db.close()
            p = Places(tmp + "/places.db")
            self.addCleanup(p.db.close)
            m = p.store.summary("a")
            self.assertEqual(len(m["objects"]), 2)
            self.assertEqual(sorted(x["visits"] for x in m["objects"]), [1, 2])
            self.assertIsNone(p.store.lookup("a", "灭火器"))
            self.assertEqual(p.store.lookup("b", "灭火器")["approach"], 4)
            instance = p.store.lookup("b", "灭火器")
            self.assertGreater(instance["sensitivity_m"], 0)
            from trail import Pose

            self.assertIsNotNone(p.store.hint("b", "four", "灭火器", Pose(0, 0, 0)))
            p.db.execute(
                """INSERT INTO assessments(site,run,data) VALUES('b','four','{"collision":true}')"""
            )
            self.assertIsNone(p.store.hint("b", "four", "灭火器", Pose(0, 0, 0)))
            self.assertTrue(p.store.lookup("b", "灭火器")["review_flag"])
            p.clear("a")
            self.assertFalse(p.store.summary("a")["objects"])
            self.assertEqual(len(p.store.summary("b")["objects"]), 1)


class Location(unittest.TestCase):
    def test_hypotheses(self):
        from location_belief import Belief
        from atlas import Transform

        h = Belief()
        a = Transform(1, 2, 0)
        b = Transform(6, 2, 0)
        self.assertTrue(h.update(1, 1, {"ref": (a, [(1, 2), (3, 4), (5, 6)])}))
        self.assertFalse(h.update(1, 2, {"ref": (b, [(7, 8), (9, 10), (11, 12)])}))
        self.assertFalse(h.update(1, 2, {"ref": (b, [(7, 8), (9, 10), (11, 12)])}))
        self.assertTrue(
            h.update(1, 3, {"ref": (b, [(7, 8), (9, 10), (11, 12), (13, 14)])})
        )
        self.assertFalse(h.update(2, 4, {}))


class Vision(unittest.TestCase):
    def test_bind(self):
        from vocabulary import associate, category

        self.assertEqual(category("去椅子附近"), "chair")
        self.assertIsNone(category("走到白门旁的第二把椅子"))
        a = {"box": [100, 200, 200, 500], "score": 0.75}
        b = {"box": [600, 200, 700, 550], "score": 0.80}
        self.assertEqual(associate([a, b], 150), a)
        self.assertIsNone(associate([a, b], None))
        self.assertIsNone(associate([b], 150))
        self.assertIsNone(associate([a, a], 150))

    def test_detector_seed(self):
        from vocabulary import bind_box
        from instance import pixel_box

        obs = dict(
            target_consistent=True, target_visible=True, target_x=175, base_y=515
        )
        hit = dict(box=[110, 220, 210, 500], x=160)
        new = bind_box(obs, hit)
        self.assertIsNotNone(pixel_box(new["target_box"], new["target_x"]))
        self.assertNotIn("target_box", bind_box(obs, dict(hit, x=420)))


class Routing(unittest.TestCase):
    def test_two_registered_trips(self):
        from planner import Places
        from trail import Mark, Pose
        from types import SimpleNamespace
        import json

        p = Places(":memory:")
        self.addCleanup(p.close)
        for trip, x, a, b in [("a", 0, 1, 2), ("b", 2, 2, 3)]:
            p.db.execute(
                "insert into map_registration values(?,?,?,?,?,?,?)",
                ("s", "current", trip, 0, 0, 0, "[]"),
            )
            p.db.execute(
                "insert into assessments values(?,?,?)",
                (
                    "s",
                    trip,
                    json.dumps(
                        dict(outcome="success", collision=False, interventions=0)
                    ),
                ),
            )
            marks = []
            for i, node in enumerate([a, None, b]):
                pose = Pose(x + i, 0, 0)
                marks.append(
                    Mark(
                        p.add_frame(
                            "s", trip, pose, "place" if node else "sample", node, None
                        ),
                        pose,
                        node,
                    )
                )
            p.traversed("s", SimpleNamespace(id=trip, points=marks))
        path = [
            Mark(50, Pose(0, 0, 0), 1),
            Mark(51, Pose(2, 3, 0), None),
            Mark(52, Pose(4, 0, 0), 3),
        ]
        pick = lambda: p.spatial.registered_return("s", "current", path, "返回起点")
        self.assertEqual([m.node for m in pick() if m.node], [1, 2, 3])
        p.db.execute("delete from assessments where run='b'")

        def verified(node):
            p.db.execute(
                "insert into run_events(site,run,data) values('s','b',?)",
                (json.dumps(dict(kind="verified", node=node, task_kind="go")),),
            )

        p.db.execute(
            "insert into passages(site,run,a,b,first,last) values('s','b',3,4,90,91)"
        )
        verified(4)
        self.assertIsNone(pick())
        verified(3)
        self.assertEqual([m.node for m in pick() if m.node], [1, 2, 3])
        p.block("s", 2, 3, "current")
        self.assertIsNone(pick())


class LocalDispatch(unittest.TestCase):
    def test_endpoint(self):
        from boundary import route_endpoint

        ctx = dict(
            current=dict(kind="revisit"),
            destination=5,
            route=dict(near=True, goal_distance_m=0.3),
        )
        self.assertIsNone(route_endpoint(ctx, 5, [(5, 0.98), (4, 0.97)]))
        self.assertIsNone(route_endpoint(ctx, 4, [(5, 0.98), (4, 0.55)]))
        self.assertEqual(route_endpoint(ctx, 5, [(5, 0.98), (4, 0.55)])["match"], 5)
        ctx["route"]["near"] = False
        self.assertIsNone(route_endpoint(ctx, 5, [(5, 0.98), (4, 0.55)]))

    def test_known(self):
        from boundary import known_observation

        ctx = dict(
            current=dict(kind="go", goal="前往椅子附近"), map_hint=dict(bearing_deg=0)
        )
        hit = dict(x=500, box=[430, 200, 570, 530], label="chair", score=0.7)
        self.assertIsNone(known_observation(ctx, hit, None))
        self.assertEqual(known_observation(ctx, hit, 3)["action"], "navigate")
        self.assertIsNone(known_observation(ctx, dict(hit, x=210), 3))
        self.assertIsNone(
            known_observation(ctx, dict(hit, box=[430, 200, 570, 810]), 3)
        )


class EndToEnd(unittest.TestCase):
    def test_revisit_no_cloud(self):
        import live, adapters
        from unittest.mock import patch

        c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        c.text = ROUTE
        r = c.worker = live.Run(c)
        self.addCleanup(r.tree.close)
        self.addCleanup(r.tools.close)
        jpg = adapters.sample()
        home, first, second = [
            c.db.save(c.site, n, jpg) for n in ["home", "plant", "extinguisher"]
        ]
        events = []

        def observe(dest, reason):
            i = r.j.index
            self.assertEqual(dest, [None, None, home, second, home][i])
            node = [first, second, home, second, home][i]
            events.append(node)
            return (
                dict(
                    action="arrived",
                    match=node,
                    scene="scene",
                    instruction="Stop.",
                    evidence="test",
                ),
                len(events),
                jpg,
            )

        def turn():
            self.assertTrue(r.j.current["initial"])
            r.j.index += 1

        def begin(*args):
            r.j.start = r.here = home
            return observe(*args)

        with (
            patch.object(r, "frame", return_value=(100, jpg)),
            patch.object(r, "ask", side_effect=AssertionError("unexpected cloud")),
            patch.object(r, "observe", side_effect=begin),
            patch.object(r, "execute_turn", side_effect=turn),
        ):
            self.assertIn("各段已完成", r.execute())
        self.assertEqual(
            events, [first] * 2 + [second] * 2 + [home] * 2 + [second] * 2 + [home] * 2
        )
        self.assertEqual(r.telemetry.calls, 0)


class CommonFrame(unittest.TestCase):
    def test_shared_reference(self):
        from site_memory import semantic_frames
        from planner import Places
        import json

        p = Places(":memory:")
        self.addCleanup(p.close)

        def register(run, ref, x):
            pairs = [[[i, 0], [x + i, 0]] for i in range(4)]
            p.db.execute(
                "insert into map_registration values(?,?,?,?,?,?,?)",
                ("s", run, ref, x, 0, 0, json.dumps(pairs)),
            )

        register("new", "base", 3)
        register("old", "base", 1)
        self.assertEqual(semantic_frames(p.db, "s", "new")["old"].point(3, 0), [5, 0])
        register("new", "different", 10)
        register("old", "different", 2)
        self.assertNotIn("old", semantic_frames(p.db, "s", "new"))


class Policy(unittest.TestCase):
    def test_binding_ambiguity(self):
        j = Journey([dict(kind="revisit", goal="椅子")], None)
        j.saved["椅子"] = 8
        j.visits = [("椅子", 7), ("椅子", 8)]
        self.assertIsNone(j.destination())

    def test_turn_and_follow(self):
        text = "右转90度，然后去椅子附近，再返回起点。"
        self.assertEqual(
            [s["kind"] for s in compile_turns(text, local_plan(text))],
            ["turn", "go", "return"],
        )
        self.assertEqual(local_plan("持续跟随穿灰色衣服的人。")[0]["kind"], "follow")
        self.assertIsNone(local_plan("跟随灰衣人但不要走动"))

    def test_recovery_choice(self):
        from skill_tree import SkillTree

        t = SkillTree()
        self.addCleanup(t.close)
        self.assertEqual(
            t.choose(
                1, recovery=["retreat", "scan_left"], allowed=["scan_left", "retreat"]
            ),
            "retreat",
        )
        self.assertEqual(t.board.plan[0], "retreat")
        self.assertEqual(
            t.choose(1, recovery=["retreat", "scan_left"], allowed=["scan_left"]),
            "scan_left",
        )


class Runtime(unittest.TestCase):
    def test_skill_ticket(self):
        from skill_tree import SkillTree

        tree = SkillTree()
        self.addCleanup(tree.close)
        log = []
        tree.choose(3, visible=True)
        self.assertEqual(
            tree.execute(3, lambda k: log.append(k) or "recheck_course"),
            "recheck_course",
        )
        with self.assertRaises(RuntimeError):
            tree.execute(3, log.append)
        tree.choose(4, route=True)
        with self.assertRaises(RuntimeError):
            tree.execute(3, log.append)
        self.assertEqual(log, ["navigate"])

    def test_revision(self):
        from planner import Places

        p = Places(":memory:")
        self.addCleanup(p.close)
        p.append_events("a", "x", [dict(kind="finish", message="failure", at="now")])
        self.assertEqual(p.store.summary("a")["experience"]["runs"], 1)
        p.clear("a")
        self.assertEqual(p.store.summary("a")["experience"]["runs"], 0)


class StoreEvents(unittest.TestCase):
    def test_named_revisit_without_cloud(self):
        from planner import target_key

        self.assertEqual(target_key("重访上次去过的会议室"), "会议室")
        self.assertEqual(
            local_plan("重访上次去过的会议室。"),
            [dict(kind="revisit", goal="重访上次去过的会议室")],
        )
        self.assertIsNone(local_plan("重访上次去过的会议室或者换个房间"))

    def test_map_revision(self):
        from planner import Places
        from trail import Pose

        p = Places(":memory:")
        self.addCleanup(p.close)
        before = p.store.summary("s")["map_version"]
        p.add_frame("s", "run", Pose(0, 0, 0), "start", 1, None)
        self.assertGreater(p.store.summary("s")["map_version"], before)
        self.assertEqual(p.store.summary("b")["map_version"], 0)
        p.clear("s")
        self.assertEqual(p.store.summary("s")["map_version"], 0)

    def test_unresolved_box(self):
        import vocabulary

        obs = dict(
            target_visible=True, target_consistent=True, target_x=None, base_y=None
        )
        self.assertEqual(
            vocabulary.bind_box(obs, dict(x=360, box=[340, 250, 380, 600])), obs
        )


class FinalLeg(unittest.TestCase):
    def test_bound_landmark_only_on_last_edge(self):
        from boundary import final_instruction

        hint = dict(
            turn_deg=-4, goal_distance_m=1.98, next_place=135, frames_left=0, near=False
        )
        obs = dict(
            action="navigate",
            match=135,
            target_consistent=True,
            target_visible=True,
            target_x=570,
        )
        goal = "red fire extinguisher by a white door"
        self.assertIn(goal, final_instruction(hint, 135, obs, goal))
        for change in (
            dict(target_visible=False),
            dict(target_consistent=False),
            dict(match=136),
            dict(target_x=120),
        ):
            self.assertIsNone(final_instruction(hint, 135, dict(obs, **change), goal))
        for change in (dict(frames_left=1), dict(near=True), dict(turn_deg=55)):
            self.assertIsNone(final_instruction(dict(hint, **change), 135, obs, goal))
        self.assertIsNone(final_instruction(hint, 135, obs, "walk to the exit"))

    def test_departure_from_final_approach(self):
        from boundary import diverging
        from trail import Pose

        origin = Pose(6.62, 3.43, -0.24)
        end = Pose(8.51, 2.84, -0.53)
        self.assertFalse(diverging(origin, origin, end))
        self.assertFalse(diverging(origin, Pose(7, 3.32, -0.18), end))
        self.assertTrue(diverging(origin, Pose(6.69, 3.39, 0.5), end))
        self.assertTrue(diverging(origin, Pose(7.17, 3.67, 1.32), end))

    def test_roll_on_dense_gentle_bend_only(self):
        from trail import Guide, Pose, Mark

        pose = Pose(0.88, 0, 0.3)
        for node, y, ok in [(None, 0.12, True), (2, 0.12, False), (None, 1, False)]:
            g = Guide(
                [
                    Mark(0, Pose(0, 0, 0), 1),
                    Mark(1, Pose(1, 0, 0), node),
                    Mark(2, Pose(1.23, y, 0), None),
                    Mark(3, Pose(2, 0.4, 0), None),
                    Mark(4, Pose(3, 0.45, 0), 5),
                ]
            )
            self.assertTrue(g.reached(pose))
            self.assertEqual(g.roll_dense(pose, 1), ok)
            if ok:
                self.assertEqual(g.target, 3)

    def test_visible_destination_does_not_update_position(self):
        from boundary import arrived_node

        self.assertIsNone(arrived_node("navigate", 135, 135, True))
        self.assertEqual(arrived_node("arrived", 135, 135, True), 135)
        self.assertEqual(arrived_node("navigate", 134, 135, True), 134)

    def test_rotate_samples_on_measured_strip(self):
        from trail import Guide, Pose, Mark

        points = [
            (2.61, 1.08),
            (3.18, 1.24),
            (3.23, 1.29),
            (3.21, 1.28),
            (3.20, 1.35),
            (3.71, 1.51),
            (4.48, 1.32),
        ]
        g = Guide([Mark(i, Pose(x, y, 0), None) for i, (x, y) in enumerate(points)])
        self.assertTrue(g.roll_dense(Pose(2.72, 0.98, 0.52), 1))
        self.assertEqual(g.target, 5)
        from spatial import smooth_corridor

        shortened = smooth_corridor(g.path, "重访刚才的目标")
        self.assertLess(len(shortened), len(g.path))
        self.assertEqual(smooth_corridor(g.path, "原路返回"), g.path)

    def test_centered_previous_station_uses_new_bearing_for_look_only(self):
        from test_recovery_plan import Recovery
        from unittest.mock import patch
        from exploration import bearing
        from trail import Pose
        import math

        for x, old, epoch, expected in [
            (653, -0.9, 0, -15),
            (347, 0.9, 0, 15),
            (653, -0.9, 1, 20),
            (653, -15, 0, 20),
            (540, -0.9, 0, 20),
        ]:
            fixture = Recovery()
            fixture.setUp()
            self.addCleanup(fixture.doCleanups)
            r = fixture.r
            r.exit_conflict = True
            pose = Pose(0.9, 0, 0)
            r.executive.landmark.last_ray = (pose, bearing(pose, x), epoch)
            with (
                patch.object(
                    r.executive, "exit_bearing", return_value=math.radians(old)
                ),
                patch.object(r, "map_hint", return_value=None),
            ):
                self.assertTrue(fixture.run_recovery("离站轨迹指向近处上一站"))
                self.assertEqual(fixture.actions, ["turn"])
                self.assertAlmostEqual(math.degrees(fixture.yaw), expected, delta=1)

    def test_terminal_monitor_brakes_once_and_keeps_goal(self):
        from unittest.mock import patch
        from live import Live, Run
        from trail import Mark, Guide, Pose

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.authorized = c.driving = True
        r = c.worker = Run(c)
        r.j = Journey([dict(kind="revisit", goal="chair")], 1)
        r.j.saved["chair"] = 2
        r.sent = True
        r.final_origin = Pose(6.62, 3.43, -0.24)
        g = Guide(
            [Mark(1, r.final_origin, 1), Mark(2, Pose(8.51, 2.84, -0.53), 2)],
            forward=True,
        )
        r.watch_guide = r.trail.active = g
        c.feedback.track.rows.append(dict(x=6.69, y=3.39, yaw=0.5))
        with patch.object(r, "brake") as brake, patch.object(r, "mark"):
            self.assertTrue(r.check_route())
            self.assertTrue(r.check_route())
            brake.assert_called_once()
        self.assertEqual(r.j.destination(), 2)
        self.assertEqual(r.final_rechecks, {0: 1})

    def test_label_recovery_requires_same_step_and_verified_visit(self):
        from planner import verified_descriptions

        events = [
            dict(
                kind="cloud",
                step=0,
                answer=dict(
                    action="arrived",
                    target_visible=True,
                    target_consistent=True,
                    goal_en="blue chair",
                ),
            ),
            dict(kind="verified", step=1, task_kind="go", node=2),
        ]
        self.assertEqual(verified_descriptions(events), {})
        events.append(dict(kind="verified", step=0, task_kind="go", node=3))
        self.assertEqual(verified_descriptions(events), {3: "blue chair"})
        events[0]["answer"]["target_consistent"] = False
        self.assertEqual(verified_descriptions(events), {})
