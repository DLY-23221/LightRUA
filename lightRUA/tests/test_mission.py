import tempfile
import unittest

from mission import Mission


class Missions(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = self.tmp.name + "/tasks.db"
        self.m = Mission(self.path, clock=lambda: self.now)
        self.addCleanup(self.m.close)

    def advance(self, seconds=5):
        self.now += seconds
        self.m.tick()
        return self.m.snapshot()

    def test_guided_revisit(self):
        self.m.command("start", "找到一间会议室，回来，再带我去刚才找到的那间会议室。")
        for _ in range(20):
            state = self.advance()
        self.assertEqual(state["status"], "done")
        path = state["path"]
        self.assertEqual([p for p in path if p in ("room", "start")][-3:], ["room", "start", "room"])

    def test_roundtrip(self):
        self.m.command("start", "找一间会议室，回来，然后再去一次")
        for _ in range(20):
            state = self.advance()
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["path"].count("room"), 2)
        self.assertEqual(state["path"][-1], "room")
        self.assertIn("start", state["path"][1:-1])
        self.assertGreater(state["calls"], 5)
        self.assertEqual(len(state["history"]), 1)

    def test_pause(self):
        self.m.command("start", "穿过走廊和办公桌，走到讲台")
        self.m.command("pause")
        self.assertEqual(self.advance(500)["index"], 0)
        self.m.command("resume")
        self.assertEqual(self.advance()["index"], 1)
        self.m.command("cancel")
        self.assertEqual(self.advance()["status"], "cancelled")

    def test_preemption_and_lost(self):
        self.m.command("start", "跟着黑衣人")
        self.assertEqual(self.advance()["status"], "following")
        old = self.m.snapshot()["version"]
        self.m.command("start", "转去跟随穿红衣服的人")
        self.assertEqual(self.advance()["target"], "红衣人")
        with self.assertRaises(ValueError):
            self.m.command("cancel", version=old)
        self.m.command("start", "找回最初那个人")
        self.assertEqual(self.m.snapshot()["status"], "searching")
        self.m.command("found")
        self.assertEqual(self.advance()["target"], "黑衣人")
        self.m.command("lost")
        self.assertEqual(self.advance(2)["status"], "waiting")
        self.assertEqual(self.advance(1)["status"], "searching")
        self.m.command("found")
        self.assertEqual(self.advance()["status"], "following")
        self.m.command("lost")
        for _ in range(7):
            self.advance()
        self.assertEqual(self.m.snapshot()["status"], "not_found")

    def test_stop_during_wait(self):
        self.m.command("start", "跟随黑衣人")
        self.advance()
        self.m.command("lost")
        self.m.command("stop")
        self.assertEqual(self.advance(6)["status"], "stopped")
        with self.assertRaises(ValueError):
            self.m.command("resume")

    def test_reopen(self):
        self.m.command("start", "去讲台")
        another = Mission(self.path)
        self.addCleanup(another.close)
        self.assertEqual(another.snapshot()["status"], "idle")
        self.assertEqual(another.snapshot()["history"][0]["status"], "interrupted")

    def test_unknown(self):
        for text in (" ", "吃饭", "找回最初那个人"):
            with self.assertRaises(ValueError):
                self.m.command("start", text)

    def test_fresh_route(self):
        self.m.command("start", "去会议室回来再去一次")
        self.m.command("start", "去会议室")
        self.assertEqual(len(self.m.snapshot()["steps"]), 3)

    def test_room_reference_not_follow(self):
        self.m.command("start", "跟随黑衣人")
        self.advance()
        self.m.command("start", "去一开始的会议室")
        self.assertEqual(self.m.snapshot()["kind"], "会议室")

    def test_invalid_preserves_active(self):
        self.m.command("start", "去会议室")
        version = self.m.version
        for t in [
            "找黑板",
            "不要去会议室",
            "找红色的门",
            "跟随红衣人和黑衣人",
            "讲台在哪儿",
            "不跟随黑衣人",
        ]:
            with self.subTest(t=t), self.assertRaises(ValueError):
                self.m.command("start", t)
            self.assertEqual(version, self.m.version)
