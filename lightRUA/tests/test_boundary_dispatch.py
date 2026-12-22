import time
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey, arrival_edge, local_plan
from trail import Mark, Pose


class BoundaryDispatch(unittest.TestCase):
    def test_go_to_keeps_sequence_and_conditions(self):
        steps = local_plan("走到入口，然后去往右前方蓝色服务台跟前，然后回到起点停下")
        self.assertEqual([s["kind"] for s in steps], ["go", "go", "return"])
        self.assertIn("右前方", steps[1]["goal"])
        self.assertIsNone(local_plan("去往接待处如果关门就去往食堂"))

    def route(self, x=0, y=0, yaw=0):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        pic = adapters.sample()
        a = c.db.save(c.site, "入口", pic)
        b = c.db.save(c.site, "前台", pic)
        r.j = Journey(
            [dict(kind="go", goal="前台"), dict(kind="return", goal="返回起点")], a
        )
        r.j.index = 1
        r.executive.enter(1, r.j.current)
        r.here = b
        r.trail.bind(0)
        for i in range(5, -1, -1):
            r.trail.capture(
                c.db,
                c.site,
                Pose(i, 0, 0),
                pic,
                "sample",
                a if i == 5 else b if i == 0 else None,
            )
        stamp = time.monotonic()
        c.feedback.track.rows.append(dict(t=stamp, x=x, y=y, yaw=yaw))
        r.frame = lambda: (stamp, pic)
        return r, a

    def test_local_intermediate_in_both_headings(self):
        for yaw, action in [(0, "navigate"), (3.1, "align")]:
            r, a = self.route(yaw=yaw)
            with (
                patch.object(r, "ask", side_effect=AssertionError("cloud")),
                patch.object(
                    r.route_vision, "observe", side_effect=AssertionError("fusion")
                ),
            ):
                obs, t, jpeg = r.observe(a)
            self.assertEqual((obs["action"], obs["match"]), (action, 0))
            if action == "navigate":
                self.assertIsNone(r.observation_issue(obs, a, t, jpeg))
            self.assertNotEqual(r.here, a)
            self.assertFalse(r.j.done)

    def test_recovery_off_path_and_destination_still_observe(self):
        for x, y, recheck in [(0, 1.3, None), (0, 0, "重定位"), (4.7, 0, None)]:
            r, a = self.route(x, y)
            if x:
                guide = r.trail.select(r.j)
                guide.cursor = guide.target = len(guide.path) - 1
            with (
                patch.object(r, "ask", side_effect=InterruptedError),
                patch.object(
                    r.route_vision, "observe", return_value=dict(status="路标未检出")
                ),
            ):
                with self.assertRaises(InterruptedError):
                    r.observe(a, recheck)

    def test_edge_mismatch_changes_view_without_repeating_cloud_pair(self):
        r, a = self.route()
        r.j = Journey([dict(kind="go", goal="前台")], a)
        r.executive.enter(0, r.j.current)
        stamp, pic = r.frame()
        obs = dict(
            action="ambiguous",
            match=0,
            evidence="缺少本体",
            target_visible=True,
            target_x=42,
            arrival_edge="scan_left",
            semantic=True,
        )
        with (
            patch.object(
                r,
                "observe",
                side_effect=[(obs, stamp, pic), AssertionError("重复看图")],
            ),
            patch.object(r, "recover_plan", side_effect=InterruptedError) as recover,
        ):
            with self.assertRaises(InterruptedError):
                r.execute()
        recover.assert_called_once()
        self.assertEqual(r.j.index, 0)

    def test_edge_hint_never_for_distant_goal_or_scene_center(self):
        obs = dict(
            target_visible=True, target_consistent=True, proximity="near", target_x=40
        )
        self.assertEqual(arrival_edge(obs, dict(proximity="absent")), "scan_left")
        self.assertEqual(
            arrival_edge(dict(obs, target_x=920), dict(proximity="uncertain")),
            "scan_right",
        )
        self.assertIsNone(arrival_edge(obs, dict(proximity="distant")))
        self.assertIsNone(
            arrival_edge(dict(obs, target_x=500), dict(proximity="absent"))
        )

    def test_reuse_pairwise_only_and_expire_departed_frames(self):
        from spatial import SequenceCache, match_sequences

        cache = SequenceCache()
        recent = [(k, k, 0, 0, b"a") for k in range(3)]
        old = {"ref": [(k, k, 0, 0, b"a") for k in range(4, 7)]}
        with (
            patch("spatial.features", return_value=(1, 2)) as encode,
            patch("spatial.score", return_value=0) as compare,
        ):
            match_sequences(recent, old, cache)
            match_sequences(recent[1:] + [(3, 3, 0, 0, b"a")], old, cache)
            self.assertEqual(encode.call_count, 7)
            self.assertEqual(compare.call_count, 12)
            self.assertEqual(len(cache.pairs), 9)
            self.assertNotIn(0, cache.keys)

    def test_model_stop_and_changed_epoch_never_use_local_dispatch(self):
        r, a = self.route()
        r.stops = 1
        with patch.object(r.route_vision, "observe", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                r.observe(a)
        r.stops = 0
        r.trail.generation = 999
        with self.assertRaisesRegex(RuntimeError, "里程参考系"):
            r.observe(a)

    def test_local_forward_revisit_uses_recorded_outbound(self):
        r, a = self.route()
        b = r.here
        r.j = Journey([dict(kind="revisit", goal="前台")], a)
        r.j.saved["前台"] = b
        r.here = a
        r.trail.points.append(Mark(42, Pose(5, 0, 0), a))
        r.c.feedback.track.rows[-1].update(x=5, yaw=3.14)
        with (
            patch.object(r, "ask", side_effect=AssertionError("cloud")),
            patch.object(
                r.route_vision, "observe", side_effect=AssertionError("fusion")
            ),
        ):
            obs, t, jpeg = r.observe(b)
        self.assertEqual(r.hint["direction"], "forward")
        self.assertEqual(obs["action"], "navigate")
        self.assertEqual(obs["match"], 0)
        self.assertIsNone(r.observation_issue(obs, b, t, jpeg))
