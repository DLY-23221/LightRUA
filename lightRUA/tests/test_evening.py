import unittest
import intent
import vocabulary

from trail import Pose


class Discovery(unittest.TestCase):
    def test_object_pronoun(self):
        self.assertEqual(vocabulary.query_label("寻找一辆小车，走到它跟前停下"), "cart")

    def test_unknown_door(self):
        goal = "自主探索寻找一间会议室，走到该会议室门口停下"
        obs = dict(
            scene="中央偏左有黑框磨砂玻璃门洞",
            branches=[430, 610],
            base_y=0,
            target_x=500,
        )
        self.assertEqual(intent.entry_decision(goal, obs, True), "inspect")
        self.assertIsNone(intent.entry_decision(goal, obs, False))
        self.assertIsNone(intent.entry_decision("进入会议室", obs, True))
        self.assertIsNone(
            intent.entry_decision(goal, dict(obs, scene="走廊远处有门牌"), True)
        )
        compatible = dict(
            obs, room_evidence="compatible", entry_side="outside", base_y=850
        )
        self.assertEqual(intent.entry_decision(goal, compatible, True), "threshold")
        self.assertNotEqual(
            intent.entry_decision(
                goal.replace("该会议室", "该办公室"), compatible, True
            ),
            "threshold",
        )


class LoadedBuild(unittest.TestCase):
    def test_live_snapshot_has_loaded_version(self):
        import live

        c = live.Live(":memory:", enabled=False)
        self.addCleanup(c.close)
        c.driving = True
        r = live.Run(c)
        s = c.snapshot("tab")
        self.assertRegex(s["build_id"], r"^4\.0\.[a-f0-9]{10}$")
        self.assertEqual(r.pending[0]["build_id"], s["build_id"])


class Appearance(unittest.TestCase):
    def test_same_view_cannot_retry_until_threshold_flips(self):
        from navigation import Landmark

        m = Landmark()
        p = Pose(13.359, 0.279, -2.702)
        self.assertFalse(m.repeat_mismatch(p, 9, 546, 0.581))
        self.assertTrue(m.repeat_mismatch(p, 9, 545, 0.562))
        self.assertTrue(m.repeat_mismatch(Pose(13.352, 0.274, -2.704), 9, 543, 0.601))
        self.assertFalse(m.repeat_mismatch(Pose(13.35, 0.27, -2.4), 9, 390, 0.64))
        self.assertFalse(m.repeat_mismatch(p, 10, 545, 0.562))
