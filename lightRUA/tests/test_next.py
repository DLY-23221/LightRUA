import math
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import cv2
import numpy as np

from trail import Mark, Pose


class Next(unittest.TestCase):
    def test_reacquire_ambiguous_and_mount(self):
        from instance import redetect

        rng = np.random.default_rng(54)
        obj = rng.integers(0, 256, (36, 30), np.uint8)
        scene = np.zeros((216, 384), np.uint8)
        self.assertIsNone(redetect(obj, scene))
        scene[60:96, 320:350] = obj
        self.assertIsNone(redetect(obj, scene))
        scene[75:111, 100:130] = obj
        self.assertEqual(redetect(obj, scene)[:2], (100, 75))
        scene[100:136, 220:250] = obj
        self.assertIsNone(redetect(obj, scene))

    def test_gap_requires_two_agreeing_new_frames(self):
        from instance import recover_refs

        rng = np.random.default_rng(48)
        a = rng.integers(0, 256, (216, 384), np.uint8)
        img = cv2.imencode(".jpg", a)[1].tobytes()
        track = [dict(box=[100, 75, 45, 30], stamp=i) for i in range(4)]
        frames = [(i, img) for i in (0, 1, 2, 3, 6, 6.2)]
        self.assertEqual(recover_refs(frames, track), [6, 6.2])
        self.assertFalse(recover_refs(frames[:-1], track))
        self.assertFalse(recover_refs(frames[:-1] + [(9, img)], track))

    def test_rejoin_needs_multiple_matches_and_distractor_margin(self):
        from spatial import distinct_edge

        self.assertTrue(distinct_edge([38, 27], [6, 8]))
        for a, b in (
            ([130, 0], [0]),
            ([55, 34], [40]),
            ([70, 32], []),
            ([13, 18], [0]),
        ):
            self.assertFalse(distinct_edge(a, b))

    def test_nearest_novel_branch_not_merely_last(self):
        from exploration import BranchBook

        b = BranchBook()
        m = Mark(1, Pose(0, 0, 0), 1)
        b.observe(m, [150, 850])
        b.advance(Pose(1, 0.7, 0))
        self.assertAlmostEqual(b.next_yaw(Pose(0, 0, 0)), math.radians(-35))
        self.assertIsNone(b.next_yaw(Pose(9, 0, 0)))
        b.observe(m, [150, 850])
        b.advance(Pose(1, -0.7, 0))
        self.assertIsNone(b.next_yaw(Pose(0, 0, 0)))

    def test_history_pipeline_orders_checks_and_no_prediction(self):
        import json

        from streams import Navigator

        events = []

        class Socket:
            def send(self, msg):
                d = json.loads(msg)["data"]
                selftest.assertEqual(d["instruction"], "")
                events.append(d["seq"])

            def recv(self, timeout):
                events.append("recv")
                return json.dumps(
                    dict(action="next", data=dict(rc=0, seq=events.count("recv") + 4))
                )

        selftest = self
        n = Navigator.__new__(Navigator)
        n.seq = 5
        n.ws = Socket()
        n.history([b"a", b"b"], lambda: None)
        self.assertEqual(events, [5, 6, "recv", "recv"])
        self.assertEqual(n.seq, 7)
        with (
            self.assertRaises(ValueError),
            patch.object(
                n.ws, "recv", return_value='{"action":"next","data":{"rc":0,"seq":13}}'
            ),
        ):
            n.history([b"c"], lambda: None)
        self.assertEqual(n.seq, 7)

    @unittest.skipUnless(find_spec("sklearn"), "offline sklearn")
    def test_whole_run_eval(self):
        from evaluate_demo import evaluate

        runs = np.repeat(["a", "b", "c"], 10)
        x = np.arange(30).reshape(-1, 1) * 0.01
        result = evaluate(x, np.repeat(x, 3, axis=1), runs)
        self.assertEqual(len(result["folds"]), 3)
        for fold in result["folds"]:
            self.assertNotIn(fold["held_out"], fold["train"])
        self.assertLess(result["mae"], result["baseline_mae"])

    @unittest.skipUnless(find_spec("mujoco"), "offline MuJoCo")
    def test_simulated_dropout_stops_commands(self):
        from sim_stress import trial

        a = trial(5, "blackout")
        self.assertTrue(a["dropouts"])
        self.assertEqual(a["expired_commands"], 0)
        self.assertEqual(a, trial(5, "blackout"))
        self.assertLess(trial(8, "nominal")["error"], 0.85)

    def test_local_join_is_stationary_and_preserves_subtask(self):
        import adapters
        from live import Live, Run
        from trail import Guide

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        pic = adapters.sample()
        g = r.trail.active = Guide([Mark(i, Pose(i, 0, 0), None) for i in range(8)])
        pose = Pose(3.3, 0.15, 0)
        with (
            patch.object(c.db, "keyframe", return_value=pic),
            patch.object(c.feedback.track, "view", return_value=dict(still=True)),
            patch.object(r, "frame_after", return_value=(2, pic)),
            patch("live.matches_edge", return_value=True) as local,
            patch("live.paired_pose", return_value=pose),
            patch.object(r, "ask") as ask,
        ):
            r.reconnect_route(g, 4, pose, c.feedback.track.generation, 1, pic)
            self.assertEqual(local.call_count, 2)
            ask.assert_not_called()
            self.assertEqual(g.cursor, 4)
            self.assertFalse(r.sent)
            self.assertFalse(c.motor)

    def test_recovery_prefers_observed_unvisited_branch(self):
        import test_recovery_plan as cases

        fixture = cases.Recovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        r = fixture.r
        r.executive.mode = "Explore"
        r.executive.branches.observe(r.trail.points[-1], [860])
        fixture.run_recovery()
        self.assertLess(fixture.yaw, 0)
        self.assertTrue(any(e["kind"] == "explore_view" for e in r.pending))


class Field1455(unittest.TestCase):
    def test_return_heading_is_a_real_step_and_wraps(self):
        from live import Live, Run
        from planner import Journey, local_plan
        from turns import compile_turns, missing_final_heading

        text = "走到绿植立柱跟前，然后走向右前方红色灭火器跟前，然后回到起点并回到初始朝向停下"
        raw = local_plan(text)
        self.assertIsNotNone(raw)
        for steps in [
            raw,
            [
                dict(kind="go", goal="A"),
                dict(kind="go", goal="B"),
                dict(kind="return", goal="回到本次起点并回到初始朝向停下"),
            ],
        ]:
            j = Journey(compile_turns(text, steps), 1)
            self.assertEqual(
                [s["kind"] for s in j.steps], ["go", "go", "return", "face"]
            )
            self.assertTrue(j.steps[-1]["initial"])
        c = Live(":memory:")
        self.addCleanup(c.close)
        r = Run(c)
        r.j = j
        j.index = 3
        r.trail.bind(4)
        r.trail.points = [
            Mark(1, Pose(0, 0, math.radians(177)), 1),
            Mark(2, Pose(0.1, 0, 0), 1),
        ]
        self.assertAlmostEqual(r.initial_delta(math.radians(-175), 4), -8)
        with self.assertRaises(RuntimeError):
            r.initial_delta(0, 5)
        self.assertTrue(
            missing_final_heading(
                [dict(text=text), dict(kind="finish", message="各段已完成")]
            )
        )

    def test_semantic_decision_projects_evidence_only(self):
        import json

        from jsonschema import ValidationError

        from planner import decide

        ctx = dict(
            current=dict(kind="go", goal="找到服务台"),
            execution=dict(mode="Navigate"),
            lock_landmark=True,
            track_instance=True,
            goal_observation=True,
            visual_leg=True,
        )
        raw = dict(
            match=0,
            proximity="distant",
            goal_en="service desk",
            base_y=452,
            target_x=350,
            target_consistent=True,
            target_identity="白色柜台",
            evidence="前方柜台",
            locked_step=0,
            action="arrived",
            speed=10,
            extra="bad",
        )

        def ask():
            reply = dict(
                output=[
                    dict(
                        type="function_call", name="observe", arguments=json.dumps(raw)
                    )
                ]
            )
            with patch("adapters.request_model", return_value=reply):
                return decide("observe", ctx, [])

        result = ask()
        self.assertEqual(result["action"], "navigate")
        self.assertNotIn("speed", result)
        self.assertNotIn("extra", result)
        self.assertTrue(result["scene"])
        del raw["base_y"]
        self.assertEqual(ask()["base_y"], 0)
        del raw["target_consistent"]
        with self.assertRaises(ValidationError):
            ask()

    def test_station_change_aligns_visible_target_away_from_old_landmark(self):
        from navigation import departure_angle

        for side in (-1, 1):
            obs = dict(
                semantic=True,
                action="navigate",
                target_visible=True,
                target_consistent=True,
                aim_x=500 + side * 163,
            )
            old = math.radians(side * 15)
            self.assertEqual(departure_angle(obs, old, -side * 17), -side * 16)
            self.assertEqual(departure_angle(obs, old, side * 17), 0)
            self.assertEqual(departure_angle(obs, -old, None), 0)
            self.assertEqual(
                departure_angle(dict(obs, target_visible=False), old, None), 0
            )

    def test_rejected_first_step_never_turns_back_along_prior_leg(self):
        from test_recovery_plan import Recovery

        fixture = Recovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        r = fixture.r
        r.exit_conflict = True
        with (
            patch.object(r.executive, "exit_bearing", return_value=math.radians(15)),
            patch.object(r, "map_hint", return_value=dict(bearing_deg=-17)),
        ):
            self.assertTrue(fixture.run_recovery("离站轨迹指向近处上一站"))
            self.assertEqual(fixture.actions, ["turn"])
            self.assertAlmostEqual(math.degrees(fixture.yaw), -17, delta=1)
            self.assertFalse(fixture.run_recovery("离站轨迹指向近处上一站"))
            self.assertEqual(fixture.actions, ["turn"])

    def test_station_search_restores_preinspection_view_not_observer(self):
        from live import Live, Run
        from planner import Journey

        c = Live(":memory:")
        self.addCleanup(c.close)
        r = Run(c)
        r.j = Journey([dict(kind="go", goal="A"), dict(kind="go", goal="B")], None)
        r.j.index = 1
        ex = r.executive
        ex.enter(0, r.j.steps[0])
        old = Pose(0.917, -0.829, -0.412)
        before = Pose(3.501, -2.097, -0.321)
        after = Pose(3.581, -2.099, 1.219)
        ex.note(1, 662, old, b"sample", 4)
        ex.inspection_start = (before, 4)
        ex.landmark.last_ray = (after, 1.0, 4)
        ex.enter(1, r.j.current)
        with (
            patch.object(
                r,
                "map_hint",
                return_value={
                    "observer": [old.x, old.y],
                    "observations": 1,
                    "source": "local",
                },
            ),
            patch.object(r, "approach_view", return_value=None),
        ):
            self.assertEqual(r.look_direction(after, 4), (-88, "handoff"))
            self.assertIsNone(r.look_direction(after, 5))
            self.assertIsNone(r.look_direction(Pose(5, -2, 1.219), 4))
            ex.look_attempts = 1
            self.assertEqual(r.look_direction(before, 4), (-35, "sighting_side"))
            ex.translation_requested = True
            self.assertIsNone(r.look_direction(before, 4))
        ex.translation_requested = False
        ex.look_attempts = 0
        with patch.object(r, "map_hint", return_value={"bearing_deg": 21}):
            self.assertEqual(r.look_direction(after, 4), (21, "map"))

    def test_endpoint_only_uses_declared_fields(self):
        import json

        from jsonschema import ValidationError

        from planner import decide

        args = dict(
            near_same=False, target_x=500, base_y=1000, evidence="未见", action="move"
        )

        def call():
            data = dict(
                output=[
                    dict(
                        type="function_call",
                        name="inspect_endpoint",
                        arguments=json.dumps(args),
                    )
                ]
            )
            with patch("adapters.request_model", return_value=data):
                return decide("inspect_endpoint", {}, [])

        self.assertNotIn("action", call())
        del args["near_same"]
        with self.assertRaises(ValidationError):
            call()

    def test_station_confirmation_missing_base_keeps_only_adjacent_near_ray(self):
        from navigation import Landmark

        pose = Pose(3.58, -2.09, 1.22)
        first = dict(
            target_visible=True,
            target_identity="A",
            target_x=610,
            base_y=980,
            action="arrived",
        )
        for end, gen, x, keep in [
            (pose, 4, 620, True),
            (pose, 5, 620, False),
            (Pose(3, -2, 1.2), 4, 620, False),
            (pose, 4, 190, False),
        ]:
            mark = Landmark()
            mark.accept(first, pose, 4, b"first")
            mark.accept(dict(first, base_y=0, target_x=x), end, gen, b"second")
            self.assertEqual(mark.arrival_ray is not None, keep)
