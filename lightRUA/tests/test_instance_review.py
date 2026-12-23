"""Stop before a close pass and separate instance identity from inferred proximity."""

import json
import time
import unittest
from unittest.mock import patch
import cv2
import numpy as np

import instance
import test_parked_goal
from planner import decide
from trail import Pose


def patch_frame(height, bottom, x=185):
    image = np.full((216, 384, 3), 155, np.uint8)
    image[bottom - height : bottom, x - 4 : x + 4] = (18, 25, 195)
    return cv2.imencode(".jpg", image)[1].tobytes()


def approaching():
    g = instance.Growth.start(patch_frame(8, 108), 482, 500)
    for i, h in enumerate([8, 9, 10, 12, 13, 16, 19, 21, 24, 28, 34]):
        g.update(0.4 * i, patch_frame(h, 104 + h))
    return g


class Scale(unittest.TestCase):
    def test_growth_near_top_clipping_before_loss(self):
        g = instance.Growth.start(patch_frame(21, 107), 482, 500)
        sizes = [
            (21, 107),
            (24, 109),
            (29, 111),
            (34, 114),
            (42, 117),
            (47, 119),
            (65, 127),
            (74, 131),
        ]
        for i, (h, b) in enumerate(sizes):
            hit = g.update(0.4 * i, patch_frame(h, b))
        self.assertTrue(hit)
        self.assertTrue(g.rapid_expansion)

    def test_no_brake_when_camera_pans_on_distant_patch(self):
        g = instance.Growth.start(patch_frame(21, 107), 482, 500)
        for i in range(10):
            self.assertFalse(
                g.update(0.4 * i, patch_frame(21, 107 + 3 * i, 185 - 5 * i))
            )

    def test_relative_scale_needs_measured_travel_and_continuity(self):
        g = approaching()
        self.assertTrue(g.nearby(4.4))
        self.assertFalse(g.nearby(9))
        self.assertFalse(g.nearby(0.05))
        self.assertTrue(g.supports_stop(patch_frame(34, 138), 482, 636, strict=True))
        self.assertFalse(g.supports_stop(patch_frame(34, 138), 610, 636, strict=True))
        g.lost = True
        self.assertFalse(g.nearby(4.4))

    def test_current_only_identity_contract(self):
        args = dict(
            same_visible=True, target_x=575, base_y=630, evidence="位于相同门框旁"
        )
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
            result = decide(
                "inspect_endpoint", dict(current_only=True, identity_only=True), []
            )
        self.assertEqual(result, args)


class Park(unittest.TestCase):
    def review(self, visible, shift=False):
        f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.j.current["goal"] = "前往门边的蓝色展架附近"
        r.growth = approaching()
        r.growth_origin = Pose(0, 0, 0)
        r.park_goal("visual_growth")
        calls = []

        def ask(name, ctx, images):
            calls.append(name)
            self.assertEqual(name, "inspect_endpoint")
            self.assertTrue(ctx["identity_only"])
            self.assertEqual(len(images), 1)
            return dict(
                same_visible=visible or len(calls) == 1,
                target_x=640 if shift and len(calls) > 1 else 482,
                base_y=630,
                evidence="当前目标",
            )

        with (
            patch.object(
                r, "frame", side_effect=lambda: (time.monotonic(), patch_frame(34, 138))
            ),
            patch.object(r, "ask", side_effect=ask),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("moved")),
        ):
            r.execute()
        self.assertEqual(r.j.done, visible and not shift)
        self.assertEqual(len(f.c.db.view(f.c.site)["nodes"]), 2 if r.j.done else 1)
        return calls

    def test_distance_cue_never_replaces_identity_or_conflicting_map(self):
        f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.growth = approaching()
        r.growth_origin = Pose(0, 0, 0)
        r.park_goal("visual_growth")
        self.assertTrue(r.scale_review("到展台附近", f.pose))
        self.assertFalse(r.scale_review("到展台旁边的椅子跟前", f.pose))
        self.assertFalse(r.scale_review("到展台附近 2 米处", f.pose))
        self.assertFalse(r.scale_review("经过展台附近", f.pose))
        self.assertFalse(r.scale_review("紧贴展台", f.pose))
        r.park_watch = object()
        self.assertFalse(r.scale_review("到展台附近", f.pose))
        r.park_watch = None
        r.growth.lost = True
        self.assertFalse(r.scale_review("到展台附近", f.pose))

    def test_nearby_uses_two_fresh_identity_reviews(self):
        self.assertEqual(len(self.review(True)), 2)

    def test_different_or_unseen_instance_is_not_arrival(self):
        self.review(False)

    def test_box_at_different_pixels_is_not_arrival(self):
        self.review(True, True)


class Memory(unittest.TestCase):
    def test_bad_binding_removed_from_search_not_history(self):
        import adapters
        from planner import Places

        p = Places(":memory:")
        self.addCleanup(p.close)
        bad = p.save("a", "展柜", adapters.sample())
        good = p.save("a", "讲台", adapters.sample())
        for step, node, goal in [(0, bad, "展柜"), (1, good, "讲台")]:
            p.append_events(
                "a",
                "r",
                [
                    dict(
                        kind="verified", task_kind="go", node=node, goal=goal, step=step
                    )
                ],
            )
        self.assertEqual(p.store.lookup("a", "展柜")["approach"], bad)
        p.add_frame("a", "r", Pose(0, 0, 0), "place", bad, adapters.sample())
        p.db.execute("INSERT INTO map_rays VALUES ('a','r',0,'展柜',1,0,0,0)")
        self.assertEqual(len(p.spatial.snapshot("a", "r")["targets"]), 1)
        p.store.reject_visit("a", "r", 0, bad, "认错实例")
        self.assertEqual(p.store.summary("a")["experience"]["verified"], 1)
        snapshot = p.spatial.snapshot("a", "r")
        self.assertEqual(snapshot["targets"], [])
        self.assertEqual(snapshot["nodes"][0]["name"], "未绑定地标")
        self.assertIsNone(p.store.lookup("a", "展柜"))
        self.assertNotEqual(p.view("a")["nodes"][0]["name"], "展柜")
        self.assertEqual(p.store.lookup("a", "讲台")["approach"], good)
        self.assertEqual(p.events("a", "r")[0]["goal"], "展柜")
        self.assertIsNotNone(p.photo("a", bad))
        with self.assertRaises(ValueError):
            p.store.reject_visit("a", "r", 1, bad, "编号不符")
        p.clear("a")
        self.assertIsNone(p.db.execute("select * from rejected_visits").fetchone())
