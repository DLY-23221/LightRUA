import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock

from trail import Pose


def row(t, x=0, yaw=0):
    return dict(t=t, x=x, y=0, yaw=yaw)


def prediction(w=0.0):
    return dict(
        speed=[0.42, 0, w],
        stop=False,
        waypoints=[[i * 0.14, 0, i * w / 3] for i in range(1, 11)],
    )


class Diagnostics(unittest.TestCase):
    def test_payload_and_bearing(self):
        from navtrace import decode, Sightings

        p = dict(
            frame_size=[800, 400],
            apos_state="rot_left",
            opos_state="point",
            opos_px=[400, 300],
        )
        data = dict(
            visible=True, pointing=p, timings_ms={"encode": 15, "bad": float("nan")}
        )
        d = decode(data)
        self.assertEqual(d["opos"], [500, 750])
        self.assertEqual(d["apos_state"], "rot_left")
        self.assertEqual(d["timings_ms"], {"encode": 15})
        s = Sightings()
        self.assertIsNone(s.update(d, 1, 0.1))
        self.assertAlmostEqual(s.update(d, 1.5, 0.12)["yaw"], 0.11, places=2)
        self.assertIsNone(s.update(d, 2, 1.2))
        for bad in [
            dict(opos_clamped=True),
            dict(opos_px=[-1, 100]),
            dict(frame_size=None),
        ]:
            self.assertIsNone(decode(dict(data, pointing=dict(p, **bad)))["opos"])
        self.assertIsNone(decode(dict(data, visible=False))["opos"])

    def test_private_baseline(self):
        from navtrace import Trace, metrics, read

        with tempfile.TemporaryDirectory() as d:
            log = Trace(Path(d))
            log("segment", task="vlnce")
            log("prediction", prediction=dict(ms=66, stop=False))
            log("request", speed=[0.3, 0, 0.1])
            log.close()
            self.assertEqual(log.path.stat().st_mode & 0o077, 0)
            self.assertEqual(metrics(read(log.path))["inference_ms"]["median"], 66)


class Motion(unittest.TestCase):
    def test_stitch_but_not_after_stop_or_gap(self):
        from course import ContinuousCourse

        c = ContinuousCourse()
        first = c.command(prediction(0.23), row(1))
        p = prediction(-0.23)
        second = c.command(p, row(1.05, 0.02))
        self.assertLess(abs(second[2] - first[2]), 0.17)
        self.assertEqual(c.command(dict(stop=True), row(1.06)), [0, 0, 0])
        self.assertAlmostEqual(c.command(prediction(-0.23), row(1.1))[2], -0.23)
        self.assertAlmostEqual(c.command(prediction(0.23), row(2))[2], 0.23)

    def test_progress_uses_capture_and_local_turn(self):
        from course import ContinuousCourse

        c = ContinuousCourse()
        p = prediction()
        for i, pt in enumerate(p["waypoints"]):
            pt[2] = max(0, i - 1) * 0.065
        p["capture_pose"] = Pose(0, 0, 0)
        v = c.command(p, row(1, 0.3))
        self.assertGreater(v[2], 0.05)
        self.assertIsNone(c.command(p, row(1.1, 1.42)))

    def test_pivot_unchanged(self):
        from course import ContinuousCourse

        c = ContinuousCourse()
        c.command(prediction(), row(1))
        p = dict(
            speed=[0, 0, -0.9],
            stop=False,
            waypoints=[[0, 0, -0.3 * i] for i in range(1, 11)],
        )
        self.assertEqual(c.command(p, row(1.05)), p["speed"])


class Routes(unittest.TestCase):
    def test_native(self):
        from continuous_route import compile_route

        text = "Walk through the doorway, turn right and stop by the bookshelf."
        self.assertEqual(compile_route(text)[0]["native_instruction"], text)
        z = compile_route(
            "沿着走廊直走，经过椅子，右转，到书架前停下，然后返回起点并恢复初始朝向"
        )
        self.assertEqual([s["kind"] for s in z], ["go", "return"])
        self.assertIn("turn right", z[0]["native_instruction"].lower())
        self.assertEqual(z[0]["goal"], "书架")

    def test_keep_visits(self):
        from continuous_route import compile_route

        for t in (
            "去椅子，再去书架，然后回来",
            "穿过走廊，到门口停下，再去书架",
            "跟随穿黑衣的人",
            "Go to the chair, then go to the table.",
            "Turn right 90 degrees",
            "Walk to the door then return home",
            "经过门，去刚才的椅子",
            "不要穿过门，沿着走廊直走",
        ):
            self.assertIsNone(compile_route(t), t)


class Integration(unittest.TestCase):
    def test_plan_and_return(self):
        from rua_runtime import MissionTools
        from turns import compile_turns

        r = Mock(
            text="沿着走廊直走，经过椅子，右转，到书架前停下，然后返回起点并恢复初始朝向",
            picture_ids=[],
        )
        steps, local = MissionTools._invoke(Mock(run=r), "plan_mission", ({}, []))
        self.assertTrue(local)
        r.ask.assert_not_called()
        self.assertEqual(
            [s["kind"] for s in compile_turns(r.text, steps)], ["go", "return", "face"]
        )

    def test_handoff_requires_verified_neighbor(self):
        from live import LegContext
        import adapters

        p = Pose(0, 0, 0)
        pic = adapters.sample()
        leg = LegContext(
            (0, 2, "go", "a"), p, [(i, pic) for i in range(8)], Mock(alive=True)
        )
        leg.stationary = (8, pic)
        key = (1, 2, "go", "b")
        self.assertFalse(leg.seed(key, p, 10, pic))
        leg.verified_next = 1
        self.assertTrue(leg.seed(key, p, 10, pic))
        self.assertFalse(leg.seed((1, 3, "go", "b"), p, 10, pic))
        self.assertFalse(leg.seed((1, 2, "route", "b"), p, 10, pic))
        self.assertFalse(leg.seed(key, Pose(0.5, 0, 0), 10, pic))
        leg.nav.alive = False
        self.assertFalse(leg.seed(key, p, 10, pic))

    def test_home_retarget(self):
        from trail import Mark, HomeGuide

        g = HomeGuide(Mark(1, Pose(0, 0, 0), 1), Mark(2, Pose(5, 0, 0), 2))
        self.assertIsNone(g.refresh(Pose(0.05, 0, 0)))
        hint = g.refresh(Pose(1, 0, 0.25))
        self.assertEqual(hint["distance_m"], 4)
        self.assertLess(hint["turn_deg"], 0)
        self.assertIsNone(g.refresh(Pose(1.05, 0, 0.26)))
        self.assertIsNone(g.refresh(Pose(1.1, 0, 2.8)))

    def test_history_sampling(self):
        from streams import sample_history

        frames = [(i / 30, b"frame") for i in range(24)]
        selected = sample_history(frames, 0, 0.80)
        self.assertEqual(len(selected), 4)
        self.assertLess(selected[0][0], 0.3)
        self.assertGreater(selected[-1][0], 0.55)
        self.assertEqual(sample_history([(1, b"x")], 1, 2), [])


class Navigation(unittest.TestCase):
    def test_grid_has_lookahead_only_over_free_cells(self):
        from route_grid import Costmap, GridGuide
        from trail import Mark

        g = Costmap([(0, 0), (2, 2)])
        g.floor[:] = 1
        path = [
            Mark(i, Pose(x, y, 0), None)
            for i, (x, y) in enumerate([(0, 0), (0.6, 0), (0.6, 1)])
        ]
        guide = GridGuide(path, forward=True)
        guide.grid = g
        self.assertGreater(guide.lookahead(Pose(0, 0, 0)).y, 0)
        g.floor[:] = 0
        g.add_track([(0, 0), (0.6, 0), (0.6, 1)])
        self.assertEqual(guide.lookahead(Pose(0, 0, 0)).y, 0)
        self.assertEqual(guide.cursor, 1)

    def test_history_does_not_override_verified_shortcut(self):
        from tests.test_home_navigation import HomeNavigation
        from route_grid import Costmap
        from trail import Guide, HomeGuide

        f = HomeNavigation()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        guide = Guide(list(reversed(r.trail.points)))
        r.grid = Costmap([(0, 0), (3, 3)])
        r.grid.floor[:] = 1
        self.assertIsInstance(
            r.home_candidate(guide, guide.path[0].pose, None, guide.path), HomeGuide
        )
        r.grid.floor[:] = 0
        self.assertIsNone(r.home_candidate(guide, guide.path[0].pose, None, guide.path))

    def test_local_start_does_not_claim_arrival(self):
        import boundary

        ctx = dict(current=dict(kind="go", goal="椅子"), visual_leg=True)
        d = dict(label="chair", x=490, box=[420, 260, 560, 500], score=0.8)
        obs = boundary.visible_start(ctx, d)
        self.assertEqual(obs["action"], "navigate")
        self.assertFalse(obs["match"])
        for change in [
            dict(stops=1),
            dict(locked_identity="another"),
            dict(exit_landmark=True),
            dict(map_hint={"bearing_deg": 50}),
        ]:
            self.assertIsNone(boundary.visible_start(dict(ctx, **change), d))
        for change in [
            dict(score=0.36),
            dict(box=[400, 200, 580, 850]),
            dict(label="plant"),
        ]:
            self.assertIsNone(boundary.visible_start(ctx, dict(d, **change)))

    def test_departure_decouples_turn_from_drift(self):
        from navigation import departure_twist, departure_overlap

        pivot = departure_twist([0.007, -0.0056, 0.9415])
        self.assertEqual(pivot, [0.0, 0.0, 0.9415])
        self.assertFalse(departure_overlap(0.61, pivot, 0.65))
        arc = [0.43, 0.08, 0.4]
        self.assertEqual(departure_twist(arc), arc)
        self.assertTrue(departure_overlap(0.2, arc, 0.65))

    def test_clock_ends_without_hardware(self):
        import threading
        from server import FeedbackClock

        event = threading.Event()
        c = Mock(active=True, driving=True, lock=threading.RLock())
        c.tick.side_effect = event.set
        clock = FeedbackClock(c)
        clock.start()
        try:
            self.assertTrue(event.wait(1))
        finally:
            clock.close()
        self.assertFalse(clock.is_alive())


class Pipeline(unittest.TestCase):
    def test_local_candidate_reaches_live_path(self):
        from live import Live, Run
        from planner import Journey
        from unittest.mock import patch
        import adapters

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.use_world = True
        c.text = "去椅子，然后返回起点"
        r = Run(c)
        r.j = Journey(
            [dict(kind="go", goal="椅子"), dict(kind="return", goal="起点")], None
        )
        r.executive.enter(0, r.j.current)
        c.feedback.track.rows.append(row(1))
        pic = adapters.sample()
        r.frame = lambda: (1, pic)
        hit = dict(label="chair", x=490, box=[420, 260, 560, 500], score=0.8)
        with (
            patch("vocabulary.observe", return_value={-1: hit}),
            patch.object(r, "ask", side_effect=AssertionError("cloud")),
        ):
            obs = r.observe(None)[0]
        self.assertEqual(obs["action"], "navigate")
        self.assertEqual(r.telemetry.cloud["local_checks"], 1)

    def test_native_single_episode_and_stop(self):
        import time
        from unittest.mock import MagicMock, patch
        from live import Live, Run
        import adapters

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        c.text = "Walk through the doorway, turn right and stop by the bookshelf."
        r = Run(c)
        pic = adapters.sample()
        nav = MagicMock()
        nav.step.side_effect = [
            prediction(),
            prediction(),
            prediction(),
            dict(speed=[0, 0, 0], stop=True),
        ]
        c.feedback.track.rows.append(row(time.monotonic()))
        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), pic)),
            patch.object(r, "wait_authorization"),
            patch.object(c.engines, "open", return_value=nav) as op,
            patch.object(
                r, "emit", side_effect=lambda *_, path=None: setattr(r, "sent", True)
            ) as emit,
            patch.object(r, "observe", side_effect=InterruptedError),
            patch.object(r, "ask", side_effect=AssertionError("cloud")),
            self.assertRaises(InterruptedError),
        ):
            r.execute()
        op.assert_called_once()
        self.assertTrue(r.j.start)
        self.assertFalse(r.j.done)
        self.assertEqual(emit.call_count, 1)
        self.assertEqual([a.args[1] for a in nav.step.call_args_list], [c.text] * 4)
        self.assertTrue(r.j.current["dispatched"])
        self.assertIsNone(r.plan)

    def test_non_motion_advisory(self):
        from streams import Navigator

        nav = Navigator.__new__(Navigator)
        nav.seq = 0
        nav.horizon = 10
        nav.dt = 0.1
        nav.call = Mock(
            return_value=dict(
                seq=0,
                stop=False,
                actions=dict(actions=prediction()["waypoints"]),
                pointing=dict(apos_state="wait"),
            )
        )
        result = nav.step(b"x", "Walk.")
        self.assertTrue(result["stop"])
        self.assertEqual(result["speed"], [0, 0, 0])
        self.assertFalse(result["model_stop"])


class Replay(unittest.TestCase):
    def test_pairs_by_exact_stamp_not_nearby_frame(self):
        from replay_course import compare

        rows = [row(1), row(1.1, 0.04), row(1.2, 0.08), row(1.3, 0.12)]
        events = [
            dict(kind="prediction", stamp=1.0, prediction=prediction(0.23)),
            dict(kind="request", t=1.1, trial="a", frame=1.0, controller=False),
            dict(kind="prediction", stamp=1.1, prediction=prediction(-0.23)),
            dict(kind="request", t=1.2, trial="a", frame=1.1, controller=False),
            dict(kind="request", t=1.3, trial="a", frame=1.11, controller=False),
        ]
        res = compare(events, {"a": rows})
        self.assertEqual(res["paired"], 2)
        self.assertLess(res["updated"]["p95"], res["baseline"]["p95"])


class Impulse(unittest.TestCase):
    def test_moving_pivot_with_counterturn(self):
        from course import ContinuousCourse

        c = ContinuousCourse()
        c.launched = True
        for sign in (1, -1):
            path = [
                [i * 0.14, sign * min(i * 0.022, 0.08), sign * h]
                for i, h in enumerate(
                    (0.31, 0.21, 0.02, -0.16, -0.31, -0.32, -0.3, -0.28, -0.25, -0.21)
                )
            ]
            p = dict(speed=[0.006, -0.005, 0.93 * sign], stop=False, waypoints=path)
            v = c.command(p, row(1))
            self.assertEqual(v[:2], p["speed"][:2])
            self.assertLess(abs(v[2]), 0.4)
            self.assertGreaterEqual(v[2] * sign, 0)

    def test_yaw_change_during_inference_never_reverses_strongly(self):
        from course import ContinuousCourse

        p = prediction(0.21)
        p["capture_pose"] = Pose(0, 0, 0)
        v = ContinuousCourse().command(p, row(1, 0.01, 0.48))
        self.assertGreater(v[2], 0)


class Boundaries(unittest.TestCase):
    def test_do_not_merge_real_visits_or_side_effects(self):
        from continuous_route import compile_route

        for text in (
            "沿着走廊直行，到沙发，再到书架",
            "经过桌子并拍照，到椅子",
            "Walk to the door, then turn right and stop at the desk.",
            "穿过门，再去刚才的地方",
            "沿着走廊直行，右转90度，然后到门前",
            "经过书架，停下来，前往门口",
            "经过桌子，前往左边的门并等待",
        ):
            self.assertIsNone(compile_route(text, lambda t: "walk to the chair"), text)

    def test_translate_text_only(self):
        from rua_runtime import MissionTools

        r = Mock(text="穿过长长的拱门，然后右转，走到蓝色的沙发旁停下", picture_ids=[])
        r.ask.return_value = dict(
            instruction="Walk through the long arch, turn right, then stop by the blue sofa."
        )
        steps, local = MissionTools._invoke(
            Mock(run=r), "plan_mission", ({}, [b"jpeg"])
        )
        self.assertFalse(local)
        self.assertEqual(steps[0]["goal"], "蓝色的沙发")
        self.assertEqual(r.ask.call_args.args[-1], [])
        r.ask.assert_called_once()

    def test_thin_stationary_not_moving(self):
        from streams import sample_history

        frames = [(i / 10, b"x") for i in range(1, 5)]
        self.assertEqual(len(sample_history(frames, 0, 0.5, stationary=True)), 1)
        self.assertEqual(len(sample_history(frames, 0, 0.5)), 4)

    def test_prior_brake_resets_steering(self):
        from course import ContinuousCourse

        course = ContinuousCourse()
        course.command(prediction(0.23), row(1))
        course.discard()
        self.assertEqual(course.command(prediction(-0.23), row(1.05))[2], -0.23)


class Shortcuts(unittest.TestCase):
    def test_corner_cut_advances_only_on_observed_chord(self):
        import math
        from route_grid import Costmap, GridGuide
        from trail import Mark

        g = Costmap([(0, 0), (2, 2)])
        g.add_track([(0, 0), (0.8, 0), (0.8, 1), (0.8, 2)])
        path = [
            Mark(i, Pose(x, y, 0), None)
            for i, (x, y) in enumerate([(0, 0), (0.8, 0), (0.8, 2)])
        ]
        guide = GridGuide(path, forward=True)
        guide.grid = g
        p = Pose(0.55, 0.31, math.pi / 2)
        self.assertFalse(guide.reached(p))
        g.floor[:] = 1
        self.assertTrue(guide.reached(p))
        self.assertTrue(guide.continue_edge(p, 1))
        self.assertEqual(guide.target, 2)
        self.assertFalse(guide.reached(p))

    def test_stop_handoff_only_after_next_visit_is_bound(self):
        from live import LegContext
        import adapters

        p = Pose(0, 0, 0)
        pic = adapters.sample()
        key = (0, 2, "go", "a")
        leg = LegContext(key, p, [(i, pic) for i in range(8)], Mock(alive=True))
        leg.stop_only = True
        leg.stationary = (8, pic)
        self.assertFalse(leg.seed(key, p, 10, pic))
        self.assertFalse(leg.seed((1, 2, "go", "b"), p, 10, pic))
        leg.verified_next = 1
        self.assertTrue(leg.seed((1, 2, "go", "b"), p, 10, pic))


class LastView(unittest.TestCase):
    def test_hint_survives_stop_only_with_consistent_opos(self):
        from navtrace import Sightings

        track = Sightings()
        data = dict(visible=True, opos=[420, 600])
        track.update(data, 0, 0.1)
        self.assertIsNotNone(track.update(dict(data, stop=True), 0.5, 0.12))
        self.assertIsNone(track.update(dict(data, stop=True, visible=False), 0.6, 0.1))

    def test_single_station_distant_candidate(self):
        import boundary

        ctx = dict(current=dict(kind="go", goal="椅子"))
        hit = dict(label="chair", x=490, box=[420, 260, 560, 500], score=0.8)
        self.assertEqual(boundary.visible_start(ctx, hit)["action"], "navigate")

    def test_frame_orientation_conflict_rejected(self):
        from continuous_route import compile_route

        for wrong in (
            "Walk through the arch, turn left and go to the sofa.",
            "Walk through the arch, turn right and back up.",
        ):
            self.assertIsNone(
                compile_route("穿过拱门，右转，到沙发附近", lambda text: wrong)
            )
