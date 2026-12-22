import json
import unittest

from planner import Places
from teach_train import train


class TrainTests(unittest.TestCase):
    def setUp(self):
        places = Places(":memory:")
        self.addCleanup(places.close)
        self.db = places.db

    def demo(self, run, site="a", state="complete", goal="门", moving=True):
        self.db.execute(
            "INSERT INTO demos VALUES(?,?,?,?,?)", (site, run, run, goal, state)
        )
        for i in range(12):
            pad = dict(keys=0, lx=0, ly=0.45 if moving and i < 11 else 0, rx=0)
            data = json.dumps(dict(remote=pad, odom=dict(speed=0, omega=0)))
            self.db.execute(
                "INSERT INTO demo_frames VALUES(?,?,?,?,?,?)",
                (
                    site,
                    run,
                    i,
                    data,
                    bytes([i]),
                    {2: "visible", 5: "correction", 11: "near"}.get(i, ""),
                ),
            )

    def run_train(self):
        return train(self.db, "a", "门", lambda b: [b[0] / 12, 1])

    def test_whole_holdout(self):
        self.demo("1")
        self.demo("2")
        self.demo("3", site="b")
        self.demo("4", state="interrupted")
        self.demo("5", goal="窗")
        out = self.run_train()
        self.assertEqual(out["train"], ["1"])
        self.assertEqual(out["holdout"], "2")
        self.assertEqual(out["train_n"], 12)
        self.assertEqual(out["test_n"], 12)
        self.assertEqual(out["markers"]["correction"], 2)
        self.assertGreater(out["baseline_mae"], 0)
        self.assertGreater(len(out["weights"]), 1)
        self.assertEqual(out["status_test_n"], 2)

    def test_missing_evidence(self):
        self.demo("1")
        self.demo("2", moving=False)
        with self.assertRaisesRegex(ValueError, "两段"):
            self.run_train()
        self.demo("3")
        self.db.execute("UPDATE demo_frames SET label='' WHERE label='near'")
        with self.assertRaisesRegex(ValueError, "两段"):
            self.run_train()

    def test_stop_label_ends_training_clip(self):
        self.demo("1")
        self.demo("2")
        self.db.execute(
            "UPDATE demo_frames SET label='near',data=? WHERE idx=9",
            (json.dumps(dict(remote=dict(keys=0, lx=0, ly=0, rx=0))),),
        )
        self.assertEqual(self.run_train()["test_n"], 10)

    def test_shared_route_holdout_and_missing_endpoint(self):
        for run in ["1", "2", "3"]:
            self.demo(run, goal="绿植 → 灭火器")
            if run != "3":
                self.db.execute(
                    "INSERT INTO demo_frames SELECT site,run,idx+12,data,jpeg,label FROM demo_frames WHERE run=? AND idx<12",
                    (run,),
                )
        out = train(self.db, "a", "绿植 → 灭火器", lambda b: [b[0], 1])
        self.assertEqual(out["holdout"], "3")
        self.assertEqual(out["legs"][0]["train"], ["1", "2"])
        self.assertEqual(out["legs"][0]["test_n"], 12)
        self.assertEqual(out["legs"][1]["test_n"], 0)
        self.assertEqual(out["legs"][1]["available"], 2)
        self.db.execute("delete from demos where run='3'")
        out = train(self.db, "a", "绿植 → 灭火器", lambda b: [b[0], 1])
        self.assertEqual(out["legs"][1]["holdout"], "2")
        self.assertEqual(out["legs"][1]["train_n"], 12)

    def test_reviewed_ends_do_not_change_raw_frames(self):
        from teaching import reviewed_stops

        for run in ["a1", "a2"]:
            self.demo(run, goal="去门再去窗")
            self.db.execute(
                "INSERT INTO demo_frames SELECT site,run,idx+12,data,jpeg,'' FROM demo_frames WHERE run=? AND idx<12",
                (run,),
            )
            self.db.execute("update demo_frames set label=''")
            with self.assertRaises(ValueError):
                reviewed_stops(self.db, "a", run, "门 → 窗", [10, 23])
            reviewed_stops(self.db, "a", run, "门 → 窗", [11, 23])
        out = train(self.db, "a", "门 → 窗", lambda b: [b[0], 1])
        self.assertEqual([l["test_n"] for l in out["legs"]], [12, 12])
        self.assertEqual(
            self.db.execute(
                "select count(*) from demo_frames where label!=''"
            ).fetchone()[0],
            0,
        )
        self.assertEqual(
            self.db.execute("select distinct goal from demos").fetchall(),
            [("去门再去窗",)],
        )
