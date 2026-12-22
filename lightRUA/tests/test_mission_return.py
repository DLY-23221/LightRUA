import math
import unittest
from unittest.mock import patch

import test_field_map
import test_turns

from live import Run
from planner import Journey, local_plan
from trail import Mark, Pose
from turns import compile_turns

SHORT = "右转90度，走到椅子跟前，然后返回起点并朝向面向找到的椅子方位停下"
LONG = "左转120度，找到人形机器人走到机器人跟前，然后再右转找到椅子走到椅子跟前，然后返回起点并朝向面向找到的椅子方位停下"


class Plan(unittest.TestCase):
    def test_original_order(self):
        for text, expected in [
            (SHORT, ["turn", "go", "return", "face"]),
            (LONG, ["turn", "go", "turn", "go", "return", "face"]),
        ]:
            raw = local_plan(text)
            self.assertTrue(raw)
            steps = compile_turns(text, raw)
            self.assertEqual([s["kind"] for s in steps], expected)
            self.assertEqual(steps[-1]["target"], steps[-3]["goal"])
            self.assertEqual(steps[-4]["degrees"], -90)

    def test_cloud_merged_separate_or_missing(self):
        for tail in [
            [dict(kind="return", goal="返回本次起点并朝向找到的椅子方位停下")],
            [
                dict(kind="return", goal="返回本次起点"),
                dict(kind="go", goal="在起点处转向面向刚才找到的椅子方位停下"),
            ],
            [dict(kind="return", goal="返回本次起点")],
        ]:
            steps = compile_turns(
                SHORT,
                [
                    dict(kind="go", goal="右转90度"),
                    dict(kind="go", goal="走到椅子跟前"),
                    *tail,
                ],
            )
            self.assertEqual(
                [s["kind"] for s in steps], ["turn", "go", "return", "face"]
            )
            self.assertNotIn("椅子", steps[2]["goal"])
        with self.assertRaises(ValueError):
            compile_turns(
                "去白椅子，再去红椅子，返回起点并面向椅子",
                [dict(kind="go", goal=g) for g in ["白椅子", "红椅子"]]
                + [dict(kind="return", goal="返回起点")],
            )

    def test_turn_before_search(self):
        steps = compile_turns(
            "右转找到人形机器人走到机器人跟前",
            [dict(kind="go", goal="右转找到人形机器人并走到机器人跟前")],
        )
        self.assertEqual([s["kind"] for s in steps], ["turn", "go"])

    def test_loop(self):
        from spatial import simplify_return

        xy = [
            (-1.1, -0.54),
            (-0.91, -0.47),
            (-0.04, -0.29),
            (0.93, -0.04),
            (1.95, 0.25),
            (2.96, 0.55),
            (3.01, 0.49),
            (2.18, -0.15),
            (1.42, 0.01),
            (0.42, 0.46),
            (-0.6, 0.85),
            (-1.54, 1.14),
            (-2.71, 1.13),
        ]
        path = [
            Mark(i, Pose(x, y, 0), {0: 95, 12: 94}.get(i))
            for i, (x, y) in enumerate(xy)
        ]
        short = simplify_return(path, "回起点")
        self.assertEqual((short[0], short[-1]), (path[0], path[-1]))
        self.assertLess(max(m.pose.x for m in short), 1.9)
        self.assertEqual(simplify_return(path, "请原路返回起点"), path)
        parallel = [
            Mark(i, Pose(x, y, 0), None)
            for i, (x, y) in enumerate(
                [
                    (0, 0),
                    (1, 0),
                    (2, 0),
                    (3, 0),
                    (3, 0.35),
                    (2, 0.35),
                    (1, 0.35),
                    (0, 0.35),
                ]
            )
        ]
        self.assertEqual(simplify_return(parallel, "返回"), parallel)


class Feedback(unittest.TestCase):
    setUp = test_turns.TurnTests.setUp
    sleep = test_turns.TurnTests.sleep
    send = test_turns.TurnTests.send
    execute = test_turns.TurnTests.execute

    def test_stationary_face(self):
        self.c.text = SHORT
        self.xy = (0, 0)
        r = Run(self.c)

        def setup():
            r.j = Journey(
                [
                    dict(kind="go", goal="椅子"),
                    dict(kind="return", goal="起点"),
                    dict(kind="face", target="椅子", goal="面向椅子"),
                ],
                1,
            )
            r.j.index = 2
            r.j.saved["椅子"] = 2
            r.trail.bind(self.fb.track.generation)
            r.trail.points = [Mark(1, Pose(0, -2, 0), 2)]
            return r

        with patch("test_turns.Run", side_effect=lambda c: setup()):
            result = self.execute()
        self.assertEqual(r.j.index, 3, result)
        self.assertTrue(self.commands)
        self.assertTrue(all(v[:2] == [0, 0] for v in self.commands))
        self.assertAlmostEqual(self.fb.track.rows[-1]["yaw"], -math.pi / 2, delta=0.13)


class Boundary(unittest.TestCase):
    setUp = test_field_map.Field.setUp

    def test_stall_recheck(self):
        r = self.r
        r.sent = r.rotated = True
        r.executive.landmark.accept(
            dict(target_visible=True, target_identity="白椅", target_x=560, base_y=480),
            Pose(0, 0, 0),
            0,
            self.pic,
        )
        r.approach_frames.append((0, 0, 9, Pose(2.3, 0, 0), self.pic))
        self.assertTrue(r.check_stalled_endpoint())
        with (
            patch.object(self.c.feedback.track, "view", return_value=dict(still=True)),
            patch.object(
                r,
                "ask",
                return_value=dict(
                    near_same=True, target_x=800, base_y=880, evidence="近处"
                ),
            ),
        ):
            obs = r.endpoint_candidate(
                dict(action="help"), Pose(3, 0, 0), 0, 10, self.pic, False
            )
        self.assertTrue(obs["endpoint"])
        self.assertTrue(r.check_stalled_endpoint())
        self.assertFalse(r.check_stalled_endpoint())
        self.assertEqual(r.j.index, 0)

    def test_same_pose_near_cannot_become_another_approach(self):
        lock = self.r.executive.landmark
        p = Pose(2.96, 0.55, -2.0)
        lock.accept(
            dict(
                action="arrived",
                target_visible=True,
                target_identity="白椅",
                target_x=915,
                base_y=820,
            ),
            p,
            0,
            self.pic,
        )
        other = dict(
            action="navigate",
            target_visible=True,
            target_consistent=True,
            target_x=428,
            proximity="distant",
        )
        self.assertTrue(lock.conflict(other, p, 0))
        self.assertTrue(
            lock.conflict(dict(other, action="arrived", proximity="near"), p, 0)
        )
        self.assertFalse(
            lock.conflict(
                dict(other, action="arrived", proximity="near", target_x=935), p, 0
            )
        )

    def test_right_obscured_edge(self):
        from planner import arrival_edge

        self.assertEqual(
            arrival_edge(
                dict(
                    target_visible=True,
                    target_consistent=True,
                    proximity="near",
                    target_x=815,
                ),
                dict(proximity="absent"),
            ),
            "scan_right",
        )

    def test_camera_bracket_only_on_cloud_copy(self):
        import io

        from PIL import Image

        from planner import thumb

        buf = io.BytesIO()
        Image.new("RGB", (768, 432), "white").save(buf, "JPEG")
        for mask in [True, False]:
            view = Image.open(io.BytesIO(thumb(buf.getvalue(), 384, mask_body=mask)))
            self.assertEqual(view.size, (384, 216))
            self.assertGreater(view.getpixel((267, 153))[0], 235)
            self.assertEqual(view.getpixel((346, 177))[0] < 205, mask)
            self.assertEqual(view.getpixel((305, 80))[0] < 205, mask)

    def test_face_generation_and_missing_visit(self):
        r = self.r
        r.j.steps.append(dict(kind="face", goal="面向蓝色柜台", target="蓝色柜台"))
        r.j.index = 2
        r.j.saved["蓝色柜台"] = 2
        with self.assertRaises(RuntimeError):
            r.facing_target(Pose(0, 0, 0), 0)
        r.trail.points = [Mark(123, Pose(1, 1, 0), 2)]
        with self.assertRaises(RuntimeError):
            r.facing_target(Pose(0, 0, 0), 1)
        self.assertAlmostEqual(r.facing_target(Pose(0, 0, 0), 0)[1], 45)

    def test_restart_must_relocate_before_facing(self):
        r, c = self.r, self.c
        start = c.db.save(c.site, "起点", self.pic)
        node = c.db.save(c.site, "柜台", self.pic)
        r.j = Journey(
            [
                dict(kind="go", goal="柜台"),
                dict(kind="return", goal="返回起点"),
                dict(kind="face", goal="面向柜台", target="柜台"),
            ],
            start,
        )
        r.j.index = 1
        r.j.saved["柜台"] = node
        r.trail.capture(c.db, c.site, Pose(1, 0, 0), self.pic, "place", node)
        r.checkpoint()
        r.record("finish", message="停")
        r.flush()
        resume = Run(c)
        resume.j = c.db.recovery(c.site, r.trail.id)
        self.assertEqual(resume.j.destination(), start)
        resume.j.index = 1
        resume.trail.bind(0)
        pose = Pose(0, 0, 0)
        with self.assertRaises(RuntimeError):
            resume.facing_target(pose, 0)
        from atlas import Transform

        c.db.spatial.register(
            c.site,
            resume.trail.id,
            {
                r.trail.id: (
                    Transform(yaw=math.pi / 2),
                    [((0, 0), (0, 0)), ((2, 0), (0, 2))],
                )
            },
        )
        self.assertAlmostEqual(resume.facing_target(pose, 0)[1], 90)

    def test_historical_report_never_promotes_missing_facing(self):
        from replay_spatial import analyze

        events = [
            dict(kind="start", text=SHORT),
            dict(kind="step", skill="turn_relative"),
            dict(kind="step", skill="return_to_start"),
            dict(kind="verified", completed=3),
            dict(kind="finish", message="各段已完成"),
        ]
        self.assertTrue(analyze(events)["missing_final_heading"])
        events.insert(-1, dict(kind="face_verified", error_deg=0.1))
        self.assertFalse(analyze(events)["missing_final_heading"])

    def test_stalled_approach_observes_heading_before_return_to_old_view(self):
        r = self.r
        r.sent = r.rotated = True
        lock = r.executive.landmark
        lock.accept(
            dict(target_visible=True, target_identity="白椅", target_x=560, base_y=480),
            Pose(-2.64, 1.20, -0.046),
            0,
            self.pic,
        )
        self.assertTrue(r.check_stalled_endpoint())
        pose = Pose(2.91, 0.38, 0.22)
        self.assertEqual(r.look_direction(pose, 0), (-21, "approach"))
        self.assertIsNone(r.look_direction(pose, 1))
        self.assertIsNone(r.look_direction(Pose(2.91, 3, 0.22), 0))


class InitialHeading(unittest.TestCase):
    setUp = Feedback.setUp
    sleep = Feedback.sleep
    send = Feedback.send
    execute = Feedback.execute

    def test_field1455_return_uses_actual_departure_yaw(self):
        self.xy = (0, 0)
        r = Run(self.c)
        r.j = Journey(
            [
                dict(kind="return", goal="返回起点"),
                dict(kind="face", target="初始朝向", initial=True, goal="恢复出发朝向"),
            ],
            1,
        )
        r.j.index = 1
        r.trail.bind(self.fb.track.generation)
        r.trail.points = [Mark(1, Pose(0, 0, -1.2), 1), Mark(2, Pose(0.1, 0, 0.15), 1)]
        with patch("test_turns.Run", return_value=r):
            result = self.execute()
        self.assertIn("出发航向", result)
        self.assertTrue(self.commands)
        self.assertTrue(all(cmd[:2] == [0, 0] for cmd in self.commands))
        self.assertAlmostEqual(self.fb.track.rows[-1]["yaw"], -1.2, delta=0.13)
