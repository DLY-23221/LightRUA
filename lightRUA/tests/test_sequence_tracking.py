import unittest

import cv2
import numpy as np

from planner import goal_observation
from trail import Pose


class SequenceTests(unittest.TestCase):
    def test_box_is_optional_only_for_landmark_navigation(self):
        _, fields = goal_observation(
            dict(current=dict(kind="go"), lock_landmark=True, track_instance=True)
        )
        self.assertIn("target_box", fields["properties"])
        for ctx in (dict(current=dict(kind="return")), dict(current=dict(kind="go"))):
            self.assertNotIn("target_box", goal_observation(ctx)[1]["properties"])

    def test_mask_and_box(self):
        from instance import pixel_box

        self.assertEqual(pixel_box([250, 250, 500, 750], 375), (96, 54, 96, 108))
        for b in (
            [925, 300, 989, 510],
            [300, 450, 290, 540],
            [200, 0, 500, 2000],
            [],
            None,
            [20, 300, 100, 600],
            [1.2, 2, 3, 4],
        ):
            self.assertIsNone(pixel_box(b, 375))

    def test_flow_measures_displacement(self):
        from instance import flow_agrees

        im = np.random.default_rng(31).integers(0, 256, (216, 384), dtype=np.uint8)
        nxt = cv2.warpAffine(im, np.float32([[1, 0, 9], [0, 1, 2]]), (384, 216))
        rect = (100, 50, 44, 56)
        self.assertTrue(flow_agrees(im, nxt, rect, (109, 52, 44, 56)))
        self.assertFalse(flow_agrees(im, nxt, rect, (79, 52, 44, 56)))
        self.assertFalse(flow_agrees(im, im * 0, rect, rect))

    def test_stop_on_disagreement_no_relock(self):
        from instance import trace

        class Drift:
            def init(self, image, box):
                pass

            def update(self, image):
                return True, (46, 54, 96, 108)

            def getTrackingScore(self):
                return 0.991

        img = np.random.default_rng(45).integers(0, 256, (216, 384, 3), dtype=np.uint8)
        a = cv2.imencode(".jpg", img)[1].tobytes()
        summary = trace([(1, a), (2, a), (3, a)], (96, 54, 96, 108), tracker=Drift())
        self.assertEqual(summary["end"], "flow")
        self.assertEqual([p["stamp"] for p in summary["track"]], [1])

    def test_same_task_recent_approach(self):
        from instance import select_reference

        p = Pose(3, 0, 0)
        frames = [
            (0, 0, 5.0, Pose(2.25, 0, 0), b"lost"),
            (0, 0, 4.0, Pose(2, 0, 0), b"visible"),
            (0, 1, 6.0, Pose(2.3, 0, 0), b"wrong"),
            (1, 0, 7.0, Pose(2.3, 0, 0), b"other"),
        ]
        self.assertEqual(
            select_reference(frames, 0, 0, 8, p, {4.0, 6.0, 7.0})[1], b"visible"
        )
        self.assertEqual(select_reference(frames, 0, 0, 8, p, set())[1], b"lost")
        self.assertIsNone(select_reference(frames, 0, 0, 40, p, {4.0}))

    def test_cache_reuses_sift_extractor(self):
        import relocalize

        self.assertIs(relocalize.extractor(), relocalize.extractor())

    def test_profile_rejects_cross_segment_gaps(self):
        from replay_spatial import analyze

        e = [
            dict(kind="segment", task="vlnce"),
            dict(kind="prediction", age_ms=360, prediction=dict(ms=310)),
            dict(kind="request", t=1, speed=[0.3, 0, 0]),
            dict(kind="request", t=1.1, speed=[0.3, 0, 0]),
            dict(kind="brake"),
            dict(kind="segment_end"),
            dict(kind="segment", task="vlnce"),
            dict(kind="request", t=21, speed=[0.3, 0, 0]),
        ]
        a = analyze(e)["latency_ms"]
        self.assertEqual(a["request_interval"]["p95"], 100)
        self.assertEqual(a["outside_engine"]["p50"], 50)

    def test_camera_decode_does_not_block_or_repopulate_after_disconnect(self):
        import base64
        import io
        import threading
        import time
        from types import SimpleNamespace
        from unittest.mock import patch

        from streams import Camera, Image

        cam = Camera()
        a = cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))[1].tobytes()
        p = SimpleNamespace(
            stdout=io.BytesIO(
                b"FRAME "
                + str(time.monotonic()).encode()
                + b" "
                + base64.b64encode(a)
                + b"\n"
            )
        )
        cam.proc = p
        ready = threading.Event()
        release = threading.Event()
        real_open = Image.open

        def slow(*args):
            ready.set()
            release.wait(2)
            return real_open(*args)

        with patch.object(Image, "open", slow):
            worker = threading.Thread(target=cam.read, args=(p,))
            worker.start()
            try:
                self.assertTrue(ready.wait(1))
                self.assertTrue(cam.lock.acquire(timeout=0.25))
                cam.proc = None
                cam.lock.release()
            finally:
                release.set()
                worker.join(2)
        self.assertFalse(cam.frames)

    def test_cached_map_decoding(self):
        import io

        import relocalize

        stream = io.BytesIO()
        np.savez(
            stream, features=np.ones((2, 2)), xyz=np.ones((2, 3)), params=np.ones(4)
        )
        self.assertIs(
            relocalize.decode_index(stream.getvalue()),
            relocalize.decode_index(stream.getvalue()),
        )

    def test_stopped_review_same_epoch_once_and_unavailable(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from live import Live, Run

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        r.j = SimpleNamespace(index=1)
        r.instance_key = (1, 4, (11, 11, 32, 21))
        r.instance_frames = [(i, b"jpeg") for i in range(5)]
        with patch(
            "instance.trace",
            return_value=dict(end="complete", track=[dict(stamp=i) for i in range(5)]),
        ) as track:
            self.assertEqual(r.tracked_stamps(4), set(range(5)))
            self.assertEqual(r.tracked_stamps(4), set(range(5)))
            self.assertFalse(r.tracked_stamps(5))
            r.j.index = 2
            self.assertFalse(r.tracked_stamps(4))
            track.assert_called_once()
        r.j.index = 1
        r.instance_support = None
        r.instance_frames = [(i, b"jpeg") for i in range(5)]
        with patch("instance.trace", side_effect=cv2.error("bad model")):
            self.assertFalse(r.tracked_stamps(4))

    def test_archive_uses_scaled_decode_preserves_aspect(self):
        from planner import archive_thumb

        for height, width, h, w in [
            (1080, 1920, 216, 384),
            (36, 64, 36, 64),
            (640, 480, 384, 288),
        ]:
            jpeg = cv2.imencode(".jpg", np.full((height, width, 3), 125, np.uint8))[
                1
            ].tobytes()
            got = cv2.imdecode(
                np.frombuffer(archive_thumb(jpeg), np.uint8), cv2.IMREAD_COLOR
            )
            self.assertEqual(got.shape, (h, w, 3))
            self.assertAlmostEqual(got.mean(), 125, delta=1)

    def test_replay_localization_per_route_tag(self):
        import benchmark_mapping as bm

        self.assertEqual(
            bm.by_leg([(1, "sample"), (2, "back"), (3, "back")], [2, 3], [3]),
            {
                "back": dict(frames=2, fixes=2, aligned=1),
                "other": dict(frames=1, fixes=0, aligned=0),
            },
        )

    def test_goal_optional_coordinates_do_not_override_navigation(self):
        import json
        from unittest.mock import patch

        import adapters
        from planner import decide

        ctx = dict(
            goal_observation=True,
            current=dict(kind="go", goal="蓝色标志"),
            execution=dict(mode="Navigate"),
            lock_landmark=True,
            track_instance=True,
            visual_leg=True,
        )
        good = [250, 250, 500, 750]
        for box in (None, [None], good, ["bad"]):
            raw = dict(
                scene="大厅",
                match=0,
                proximity="distant",
                evidence="蓝色",
                goal_en="blue sign",
                target_x=375,
                base_y=750,
                target_identity="蓝牌",
                target_consistent=True,
            )
            if box is not None:
                raw["target_box"] = box
            reply = dict(
                output=[
                    dict(
                        type="function_call", name="observe", arguments=json.dumps(raw)
                    )
                ]
            )
            with patch("adapters.request_model", return_value=reply) as api:
                result = decide("observe", ctx, [adapters.sample()])
            self.assertEqual(result.get("target_box"), good if box == good else [])
            self.assertEqual(result["action"], "navigate")
            api.assert_called_once()

    def test_returns_replay_excludes_self_and_other_sites(self):
        import sqlite3

        from benchmark_mapping import return_queries

        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("create table sfm_maps(site,run)")
        db.execute("insert into sfm_maps values(1,'old')")
        db.execute("create table route_frames(site,run,event,jpeg)")
        db.executemany(
            "insert into route_frames values(?,?,?,1)",
            [
                (1, "old", "back"),
                (2, "x", "back"),
                (1, "abc", "sample"),
                (1, "new", "back"),
                (1, "new", "back"),
            ],
        )
        self.assertEqual(return_queries(db, "ol"), ["new"])

    def test_ambiguous_stop_uses_supported_frame_only_as_reference(self):
        from unittest.mock import patch

        from live import Live, Run
        from planner import Journey

        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        r.j = Journey([dict(kind="go", goal="蓝色标牌")], None)
        r.executive.enter(0, r.j.current)
        r.trail.bind(0)
        r.sent = r.rotated = True
        r.executive.landmark.accept(
            dict(target_visible=True, target_identity="蓝牌", target_x=400, base_y=500),
            Pose(0, 0, 0),
            0,
            b"start",
        )
        r.approach_frames.extend(
            [(0, 0, 9, Pose(2.3, 0, 0), b"lost"), (0, 0, 8, Pose(2, 0, 0), b"visible")]
        )
        r.instance_key = (0, 0, (110, 50, 25, 35))
        r.instance_frames = [(i, b"pic") for i in range(5, 10)]
        with (
            patch.object(c.feedback.track, "view", return_value=dict(still=True)),
            patch(
                "instance.trace",
                return_value=dict(
                    end="flow", track=[dict(stamp=i) for i in range(5, 9)]
                ),
            ) as track,
            patch.object(
                r, "ask", return_value=dict(near_same=False, evidence="看不清")
            ) as ask,
        ):
            self.assertTrue(r.check_stalled_endpoint())
            track.assert_called_once()
            result = r.endpoint_candidate(
                dict(action="help"), Pose(3, 0, 0), 0, 10, b"current", False
            )
            track.assert_called_once()
            self.assertEqual(ask.call_args.args[2], [b"current", b"visible"])
            self.assertEqual(result["action"], "ambiguous")
            self.assertIsNone(c.motor)
