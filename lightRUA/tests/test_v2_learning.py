import json
import tempfile
import unittest
from pathlib import Path


class Learning(unittest.TestCase):
    def test_manual_labels_only_and_no_split_leakage(self):
        from learning import load_cases, split

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for index, site in enumerate(("a", "b", "b")):
                run = str(index)
                d = root / run
                d.mkdir()
                pred = dict(
                    stop=False,
                    speed=[0.45, 0, 0],
                    waypoints=[[0.15 * i, 0, 0] for i in range(1, 11)],
                )
                (d / "manifest.json").write_text(
                    json.dumps(
                        dict(
                            run=run,
                            site=site,
                            date="2026-01-01",
                            corrections=[dict(index=1, action="stop")],
                        )
                    )
                )
                (d / "observations.jsonl").write_text(
                    "".join(
                        json.dumps(dict(index=i, prediction=pred)) + "\n"
                        for i in [1, 2]
                    )
                )
            labels = load_cases(root)
            self.assertEqual(len(labels), 3)
            self.assertTrue(all(item["action"] == "stop" for item in labels))
            train, test = split(labels)
            self.assertEqual(
                {s["site"] for s in train} & {s["site"] for s in test}, set()
            )
            with self.assertRaises(ValueError):
                split(test)

    def test_supervision_changes_predictions_and_roundtrips(self):
        from learning import accuracy, fit

        cases = [
            dict(
                action="stop", prediction=dict(stop=True, speed=[0] * 3, waypoints=None)
            ),
            dict(
                action="forward",
                prediction=dict(
                    stop=False,
                    speed=[0.45, 0, 0],
                    waypoints=[[0.15 * i, 0, 0] for i in range(1, 11)],
                ),
            ),
        ]
        model = fit(cases)
        restored = json.loads(json.dumps(model, allow_nan=False))
        self.assertEqual(accuracy(restored, cases), 1)
        flipped = [dict(cases[1], action="stop"), dict(cases[0], action="forward")]
        self.assertEqual(accuracy(fit(flipped, initial=restored), flipped), 1)
        with self.assertRaises(ValueError):
            fit([])

    def test_turn_and_return_simulated_with_controller(self):
        from simulator import episode

        for direction in (1, -1):
            r = episode(5, direction=direction)
            self.assertTrue(r["arrived"])
            self.assertLessEqual(r["error"], 0.8)
            self.assertGreater(r["distance"], 4)
            self.assertGreater(r["updates"], r["predictions"])
            self.assertGreater(r["turns"], 0)
            self.assertEqual(r["last_speed"], [0, 0, 0])

    def test_rl_is_reproducible_and_separate_from_evaluation(self):
        from simulator import evaluate, learn

        q = learn(5, seed=3)
        self.assertEqual(q, learn(5, seed=3))
        self.assertTrue(any(any(v != 0 for v in row) for row in q.values()))
        old = json.dumps(q, sort_keys=True)
        results = evaluate(q, 3, seed=91)
        self.assertEqual(results["trials"], 3)
        self.assertEqual(old, json.dumps(q, sort_keys=True))
