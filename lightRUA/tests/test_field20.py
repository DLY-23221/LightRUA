import unittest
from unittest.mock import MagicMock

import numpy as np

from mapping import fit_plane
from motor_bridge import Watchdog
from navigation import Landmark


class FieldFailures(unittest.TestCase):
    def test_missing_target_does_not_erase_original_or_block_semantic_search(self):
        lock = Landmark()
        lock.accept(
            dict(
                target_visible=True,
                target_identity="同一物体",
                goal_en="blue marker",
                target_x=430,
                base_y=400,
            ),
            None,
            0,
            b"one",
        )
        obs = dict(
            action="navigate",
            semantic=True,
            goal_en="different marker",
            target_visible=False,
            proximity="absent",
        )
        self.assertIsNone(lock.conflict(obs, None, 0))
        self.assertEqual(
            lock.search(obs)["instruction"],
            "Look for blue marker, approach it and stop nearby.",
        )
        self.assertTrue(lock.conflict(dict(obs, action="arrived"), None, 0))
        self.assertTrue(
            lock.conflict(
                dict(obs, target_visible=True, target_consistent=False), None, 0
            )
        )

    def test_failed_move_does_not_replay_and_reports_both_errors(self):
        sport = MagicMock()
        sport.Move.return_value = -2
        sport.StopMove.return_value = -1
        guard = Watchdog(sport)
        with self.assertRaisesRegex(RuntimeError, "Move.*-2.*StopMove.*-1"):
            guard.apply(1, [0.2, 0, 0], 1.01)
        sport.Move.assert_called_once()
        self.assertIsNotNone(guard.until)

    def test_stop_retry_only(self):
        sport = MagicMock()
        sport.Move.return_value = 0
        sport.StopMove.side_effect = [-1, 0]
        guard = Watchdog(sport)
        guard.apply(1, [0.2, 0, 0], 1.01)
        guard.stop()
        sport.Move.assert_called_once()
        self.assertIsNone(guard.until)
        self.assertEqual(sport.StopMove.call_count, 2)

    def test_flat_odometry_alignment_and_degenerate_track(self):
        xyz = np.array([[x, y, 0.0] for x in range(4) for y in range(4)])
        sim = fit_plane(xyz, xyz * 2 + [1.0, 3.0, 0.0])
        np.testing.assert_allclose(sim * xyz[-1], [7, 9, 0], atol=1e-6)
        xyz[:, 1] = 0
        self.assertIsNone(fit_plane(xyz, xyz))

    def test_rua_partial_requires_new_observation_no_replay(self):
        from rua_runtime import MissionTools

        r = MagicMock()
        r.c.motor.moving = False
        r.c.feedback.expected_stop = None
        tools = MissionTools(r)
        self.addCleanup(tools.close)
        recovery = MagicMock()
        recovery.perform.return_value = False
        r.frame.return_value = (7, b"a")
        r.frame_after.return_value = (7, b"a")
        with self.assertRaisesRegex(RuntimeError, "新画面"):
            tools.call("scan_left", recovery, None)
        with self.assertRaisesRegex(RuntimeError, "未批准"):
            tools.call("navigate", "approach")
        r.segment.assert_not_called()
        r.frame_after.return_value = (8, b"b")
        tools.call("refresh_pose", 7)
        tools.call("navigate", "new instruction")
        r.segment.assert_called_once_with("vlnce", "new instruction")
        recovery.perform.assert_called_once()
        r.await_stop.assert_called_once()

    def test_map_alignment_informs_directional_planning_and_clear(self):
        import json
        from io import BytesIO
        from unittest.mock import patch

        from atlas import Transform
        from planner import Places
        from relocalize import register_maps
        from trail import Pose

        store = Places(":memory:")
        self.addCleanup(store.close)
        m = store.spatial
        ids = [
            store.add_frame("site", "old", Pose(i, 0, 0), "sample", None, None)
            for i in range(4)
        ]
        blob = BytesIO()
        np.savez(blob, xyz=np.array([[1.0, 2.0, 3.0]]))
        m.save_model("site", "old", {}, blob.getvalue(), b"ply")
        self.assertFalse(m.models("other", "new"))
        rows = [(i, i + 10.0, 1.0, 0.0, b"image") for i in range(3)]
        with (
            patch("relocalize.query_features"),
            patch(
                "relocalize.locate",
                side_effect=[dict(x=i, y=0.0, yaw=0.0) for i in range(2, -1, -1)],
            ),
        ):
            transforms = register_maps(rows, m.models("site", "new"), {})
        self.assertEqual(transforms["old"][0], Transform(10.0, 1.0, 0.0))
        m.register("site", "new", transforms)
        m.note("site", "old", 0, "走到服务台", 1.0, Pose(3.0, 0.0, 0.0), 500)
        pose = Pose(10.0, 1.0, 0.0)
        hint = m.hint("site", "new", 1, "走到服务台", pose)
        self.assertEqual(hint["observer"], [13.0, 1.0])
        self.assertNotIn("xy", hint)
        store.db.execute(
            "insert into passages(site,run,a,b,first,last,distance,corners,heading) values(?,?,?,?,?,?,?,?,?)",
            ("site", "old", 10, 11, ids[0], ids[-1], 3, "[]", 0),
        )
        store.db.execute(
            "insert into passage_frames values(?,?,?,?,?)",
            ("site", "old", ids[0], ids[-1], json.dumps(ids)),
        )
        self.assertEqual(
            m.next_viewpoint("site", "new", pose, hint["observer"], {"old"}),
            (ids[1], [11.0, 1.0]),
        )
        self.assertFalse(
            m.next_viewpoint("site", "new", Pose(13, 1, 0), [10, 1], {"old"})
        )
        store.db.execute("insert into blocked(site,a,b) values('site',10,11)")
        self.assertFalse(
            m.next_viewpoint("site", "new", pose, hint["observer"], {"old"})
        )
        store.clear("site")
        self.assertFalse(m.models("site", "new"))
