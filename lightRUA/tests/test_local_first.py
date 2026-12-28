import io
import time
import unittest
from unittest.mock import patch

from PIL import Image

import adapters
import live
import planner
from trail import Pose

ROUTE = "走到绿植立柱跟前，再走到白色大门旁灭火器跟前，再回到起点停下"


class LocalFirst(unittest.TestCase):
    def setUp(self):
        self.c = c = live.Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        c.text = ROUTE
        self.r = live.Run(c)
        self.pic = adapters.sample()

    def test_model_constant_even_on_recovery(self):
        self.assertEqual(adapters.MODEL, "qwen4-max")
        for tool in planner.SCHEMAS:
            self.assertEqual(
                planner.model_for(
                    tool,
                    dict(visual_leg=True, relocalize="复核", timeout_fallback="old"),
                ),
                "qwen4-max",
            )

    def test_route_planned_before_asking_for_a_scene(self):
        with (
            patch.object(self.r, "ask", side_effect=AssertionError("cloud planning")),
            patch.object(self.r, "frame", return_value=(1, self.pic)),
            patch.object(self.r, "observe", side_effect=InterruptedError),
        ):
            with self.assertRaises(InterruptedError):
                self.r.execute()
        self.assertEqual([s["kind"] for s in self.r.j.steps], ["go", "go", "return"])
        self.assertIn("白色大门旁灭火器", self.r.j.steps[1]["goal"])
        self.assertEqual(self.r.telemetry.calls, 0)
        self.assertTrue(any(e["kind"] == "local_plan" for e in self.r.pending))

    def test_scope(self):
        for text in (
            "走到面积最大的那个房间，如果关门就返回",
            "走到白门再找人",
            "走到绿植后右转",
            "走到地点2",
            "走到绿植，再走到绿植",
            "走到红衣人跟前并跟随",
            "走到门前，不要穿过门",
            "走到上次那个房间",
            "走到白门或绿植旁",
            "走到白门后进入房间",
            "走到门口等一下",
            "走到门前但不要进去",
            "回到起点",
            "走到椅子旁边然后去会议室再去一次",
        ):
            self.assertIsNone(planner.local_plan(text), text)
        self.assertEqual(
            len(
                planner.local_plan(
                    "先到绿植立柱附近，然后前往白门左侧的红色灭火器旁，最后返回起点。"
                )
            ),
            3,
        )
        self.assertEqual(
            len(planner.local_plan("请走到白色大门左侧的红色灭火器附近。")), 1
        )

    def test_use_local_only_after_current_step_has_independent_visual_proof(self):
        c, r = self.c, self.r
        r.j = planner.Journey(
            [dict(kind="go", goal="绿植"), dict(kind="go", goal="灭火器")], None
        )
        r.j.index = 1
        r.executive.enter(1, r.j.current)
        pose = Pose(0, 0, 0)
        g = c.feedback.track.generation
        r.executive.note(1, 510, pose, self.pic, g)
        obs = dict(
            scene="展厅",
            match=0,
            action="navigate",
            evidence="正前方可见",
            target_visible=True,
            target_consistent=True,
            target_identity="门旁红色灭火器",
            target_x=510,
            base_y=540,
            clear_leg=True,
            aim_x=510,
            near_ramp=False,
            ramp_path="none",
            instruction="Walk to the fire extinguisher.",
        )

        def ask(name, ctx, images):
            if name == "observe":
                return obs.copy()
            self.assertEqual(name, "inspect_view")
            return dict(
                visible=True, near_ramp=obs["near_ramp"], ramp_path=obs["ramp_path"]
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch("live.paired_pose", return_value=pose),
            patch.object(c.vision, "landmark_support", return_value=0.94) as support,
            patch.object(r, "ask", side_effect=ask) as api,
        ):
            r.observe(None)
            self.assertEqual(api.call_count, 2)
            r.executive.landmark.accept(obs, pose, g, self.pic)
            r.observe(None)
            self.assertEqual(api.call_count, 3)
            self.assertEqual(self.r.telemetry.cloud["local_checks"], 1)
            support.side_effect = RuntimeError("DINO unavailable")
            r.observe(None)
            self.assertEqual(api.call_count, 5)
            support.side_effect = None
            api.reset_mock()
            support.return_value = 0.68
            r.observe(None)
            self.assertEqual(api.call_count, 2)
            support.return_value = 0.99
            r.observe(None, "目标不确定")
            self.assertEqual(api.call_count, 4)
            obs.update(near_ramp=True, ramp_path="ramp_on_left")
            r.observe(None)
            self.assertEqual(api.call_count, 6)
            obs.update(near_ramp=False, ramp_path="none")
            r.observe(None)
            self.assertEqual(api.call_count, 8)
            self.assertIsNone(c.motor)

    def test_disputed_side_checks_same_aim_on_new_full_frame(self):
        c, r = self.c, self.r
        c.authorized = True
        r.j = planner.Journey(
            [dict(kind="go", goal="绿植"), dict(kind="go", goal="门边灭火器")], None
        )
        r.j.index = 1
        r.executive.enter(1, r.j.current)
        pose = Pose(0, 0, 0)
        r.executive.note(1, 568, pose, self.pic, c.feedback.track.generation)
        obs = dict(
            action="navigate",
            scene="绿植与白门",
            evidence="远处可见",
            instruction="Walk to the extinguisher.",
            target_visible=True,
            target_consistent=True,
            match=0,
            clear_leg=True,
            target_identity="门旁灭火器",
            target_x=568,
            base_y=490,
            aim_x=620,
            near_ramp=False,
            ramp_path="none",
        )
        proof = dict(visible=True, near_ramp=True, ramp_path="ramp_on_left")
        with (
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), self.pic)),
            patch("live.paired_pose", return_value=pose),
            patch.object(r, "ask") as api,
        ):
            for verdict in ("ramp_on_left", "blocked"):
                r.pending_rgb.clear()
                before = len(r.pending)
                api.reset_mock()
                api.side_effect = [obs.copy(), proof, dict(proof, ramp_path=verdict)]
                result, _, _ = r.observe(None)
                self.assertEqual(api.call_count, 3)
                frames = [e for e in r.pending[before:] if e["kind"] == "review_frame"]
                self.assertEqual(
                    [e["tool"] for e in frames],
                    ["observe", "inspect_view", "inspect_view"],
                )
                self.assertEqual(
                    [e["stamp"] for e in frames], [v[2] for v in r.pending_rgb]
                )
                self.assertEqual(
                    [Image.open(io.BytesIO(v[3])).width for v in r.pending_rgb],
                    [896, 896, 1536],
                )
                self.assertEqual(frames[1]["detail_x"], 568)
                self.assertIsNone(frames[2]["detail_x"])
                self.assertEqual(api.call_args_list[1].args[1]["detail_x"], 568)
                self.assertEqual(
                    api.call_args_list[2].args[1], dict(current=r.j.current, aim_x=620)
                )
                if verdict == "blocked":
                    self.assertFalse(result["clear_leg"])
                    self.assertIn("受阻", result["corridor_issue"])
                else:
                    self.assertTrue(result["side_verified"])
