import json
import unittest

import numpy as np

from arrival import Shadow, matches, train
from local_vision import SHA256
from planner import Places

GOAL = "前往绿植立柱跟前 → 前往白门旁灭火器跟前 → 返回起点"
STEPS = [
    dict(kind="go", goal="走到中央棕色立柱旁的绿植立柱跟前"),
    dict(kind="go", goal="走到右侧远处白色大门旁的红色灭火器跟前"),
    dict(kind="return", goal="回到起点停下"),
]


class TestArrival(unittest.TestCase):
    def setUp(self):
        self.places = Places(":memory:")
        self.addCleanup(self.places.close)
        self.db = self.places.db

    def add(self, run, state="complete", review=False, moving=False):
        self.db.execute(
            "INSERT INTO demos VALUES(?,?,?,?,?)", ("a", run, run, GOAL, state)
        )
        if review:
            self.db.execute(
                "INSERT INTO demo_routes VALUES(?,?,?,?,?)",
                ("a", run, GOAL, "[21,41,61]", "review"),
            )
        for i in range(61):
            near = i > 0 and i % 20 == 0
            data = dict(
                odom=dict(x=i * 0.2, y=0, speed=0, omega=0),
                remote=dict(keys=0, lx=0, ly=float(not near or moving), rx=0),
            )
            self.db.execute(
                "INSERT INTO demo_frames VALUES(?,?,?,?,?,?)",
                ("a", run, i + 1, json.dumps(data), bytes([i]), "near" if near else ""),
            )

    def test_observe_does_not_load_training_classifier(self):
        from test_boundary_dispatch import BoundaryDispatch

        fixture = BoundaryDispatch()
        self.addCleanup(fixture.doCleanups)
        run, dest = fixture.route()
        queries = []
        run.c.db.db.set_trace_callback(queries.append)
        obs, _, _ = run.observe(dest)
        self.assertEqual(obs["action"], "navigate")
        self.assertFalse(any("demo_arrival" in q.lower() for q in queries))
        self.assertIsNone(run.c.motor)

    def test_scope(self):
        self.assertTrue(matches(GOAL, STEPS))
        self.assertFalse(matches(GOAL, STEPS[::-1]))
        self.assertFalse(
            matches(GOAL, [STEPS[0], dict(kind="go", goal="前往白门"), STEPS[2]])
        )
        self.assertFalse(
            matches(
                GOAL, [STEPS[0], dict(kind="go", goal="前往蓝门旁的灭火器"), STEPS[2]]
            )
        )

    def test_whole_trips_and_clear(self):
        self.add("i", "interrupted")
        self.add("r", review=True)
        self.add("m", moving=True)
        self.add("1")
        self.add("2")

        def encode(pic):
            return np.eye(61)[pic[0]]

        self.assertIsNone(train(self.db, "a", GOAL, encode))
        self.add("3")
        from evaluate_arrival import dense

        model = train(self.db, "a", GOAL, encode)
        metrics = list(dense(self.db, "a", model, encode))
        self.assertEqual(len(metrics), 3)
        self.assertTrue(all(m["frames"] == 63 and m["early"] == 0 for m in metrics))
        self.assertEqual(model["runs"], ["1", "2", "3"])
        self.assertEqual(model["legs"][1]["metrics"]["hits"], 3)
        self.db.execute(
            "INSERT INTO demo_arrival VALUES(?,?,?,?)",
            ("a", GOAL, json.dumps(model), "log"),
        )
        self.assertIsNone(Shadow.load(self.db, "b", STEPS))
        s = Shadow.load(self.db, "a", STEPS)
        self.assertFalse(s.predict(0, encode(bytes([0])))["near"])
        hit = s.predict(0, encode(bytes([20])))
        self.assertTrue(hit["near"])
        self.assertGreater(hit["progress"], 0.95)
        self.assertLess(s.predict(1, encode(bytes([20])))["progress"], 0.05)
        model["feature_sha256"] = SHA256 + "!"
        self.db.execute("UPDATE demo_arrival SET data=?", (json.dumps(model),))
        self.assertIsNone(Shadow.load(self.db, "a", STEPS))
        self.places.clear("a")
        self.assertFalse(self.db.execute("SELECT * FROM demo_arrival").fetchall())
