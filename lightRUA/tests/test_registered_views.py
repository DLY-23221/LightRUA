"""Remember vantage directions even if the metric or identity estimate is absent."""

import json
import math
import unittest

from atlas import Transform
from planner import Places
from trail import Pose


class Views(unittest.TestCase):
    def setUp(self):
        self.db = Places(":memory:")
        self.addCleanup(self.db.close)
        self.store = self.db.store
        self.pose = Pose(0, 0, 0)

    def visit(
        self,
        ref,
        point,
        name="服务台",
        *,
        step=0,
        site="A",
        transform=Transform(),
        pairs=3,
        observers=(),
    ):
        baseline = [(0, 0), (1, 1), (0, 2)]
        matches = [(p, transform.point(*p)) for p in baseline[:pairs]]
        self.db.spatial.register(site, "current", {ref: (transform, matches)})
        self.db.db.execute(
            "INSERT INTO object_visits VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                site,
                ref,
                step,
                ref,
                name,
                step,
                "null",
                json.dumps(observers),
                json.dumps(point),
                0,
                "",
            ),
        )

    def views(self, text="前往服务台", pose=None):
        return self.store.view_candidates("A", "current", text, pose or self.pose)

    def test_missing_metric_location_does_not_imply_missing_direction(self):
        self.visit("one", [3, 0], transform=Transform(2, 1, math.pi / 2))
        self.assertEqual(
            self.views(pose=Pose(2, 0, math.pi / 4)),
            [
                dict(
                    source="registered_view",
                    bearing_deg=45.0,
                    observations=1,
                    exact=True,
                )
            ],
        )
        self.assertIsNone(self.store.hint("A", "current", "前往服务台", self.pose))
        self.assertIsNone(
            self.store.registered_direction("A", "current", "前往服务台", self.pose)
        )

    def test_verified_id_uses_stored_site_run_and_node_and_never_guesses(self):
        event = dict(
            kind="verified", goal="走到服务台", task_kind="go", step=0, node=42
        )
        self.assertIsNone(self.store.verified_id("A", "one", 42))
        self.db.append_events("A", "one", [event])
        before = self.db.db.total_changes
        self.assertEqual(self.store.verified_id("A", "one", 42), "obj_one_0")
        self.assertIsNone(self.store.verified_id("A", "other", 42))
        self.assertIsNone(self.store.verified_id("B", "one", 42))
        self.assertIsNone(self.store.verified_id("A", "one", 43))
        self.assertEqual(before, self.db.db.total_changes)
        self.db.append_events("A", "one", [dict(event, goal="去椅子", step=1)])
        self.assertIsNone(self.store.verified_id("A", "one", 42))
        self.assertEqual(self.store.verified_id("A", "one", 42, step=0), "obj_one_0")
        self.assertEqual(self.store.verified_id("A", "one", 42, step=1), "obj_one_1")
        self.store.reject_visit("A", "one", 1, 42, "mistaken")
        self.assertEqual(self.store.verified_id("A", "one", 42), "obj_one_0")
        self.store.reject_visit("A", "one", 0, 42, "mistaken")
        self.assertIsNone(self.store.verified_id("A", "one", 42))

    def test_committed_identity_overrides_prediction_in_both_journals(self):
        event = dict(
            kind="verified", goal="去服务台", task_kind="go", node=42, memory_id="wrong"
        )
        rows = [
            dict(event, step=0),
            dict(event, step=1, goal="再去一次", task_kind="revisit"),
            dict(event, step=2, goal="去椅子"),
            dict(event, step=3, goal="返回", task_kind="return"),
            dict(event, step=4, goal="再去一次", task_kind="revisit"),
        ]
        self.db.append_events("A", "trip", rows)
        expected = ["obj_trip_0", "obj_trip_0", "obj_trip_2", None, None]
        saved = self.db.events("A", "trip")
        site = [
            json.loads(r[0])
            for r in self.db.db.execute(
                "SELECT detail FROM site_experience WHERE site='A' AND run='trip' ORDER BY step"
            )
        ]
        for journal in (rows, saved, site):
            self.assertEqual([e.get("memory_id") for e in journal], expected)
        self.db.append_events("A", "trip", [dict(event, step=0, node=89, at="later")])
        self.assertNotIn("memory_id", self.db.events("A", "trip")[-1])

    def test_suffix_is_not_identity_and_qualifiers_are_preserved(self):
        def remember(ref, label):
            self.visit(ref, [4, 1], label, observers=[[1, 0], [2, 1]])
            self.db.db.execute(
                "UPDATE object_visits SET position='[4,0]', support=2 WHERE run=?",
                (ref,),
            )

        def hint(goal):
            return self.store.hint("A", "current", goal, self.pose)

        remember("compound", "去副服务台")
        self.assertIsNone(hint("去服务台"))
        remember("specific", "走到白门旁的红色服务台跟前")
        self.assertIsNone(hint("去红色服务台"))
        self.assertIsNone(hint("去黑门旁的红色服务台"))
        self.assertEqual(hint("去白门旁红色服务台")["object_id"], "specific")
        remember("red", "去红色服务台")
        self.assertEqual(hint("去服务台")["object_id"], "red")
        remember("green", "去绿色服务台")
        self.assertIsNone(hint("去服务台"))
        remember("plain", "去服务台")
        self.assertEqual(hint("去服务台")["object_id"], "plain")
        self.assertEqual(hint("去红色服务台")["object_id"], "red")
        remember("duplicate", "去白门旁边的红色服务台")
        self.assertIsNone(hint("去白门旁的红色服务台"))

    def test_single_vote_per_trip_and_alternative_directions(self):
        self.visit("one", [4, 0])
        self.visit("one", [4, 0], step=1)
        self.visit("two", [4, 1])
        self.visit("three", [-2, 0])
        candidates = self.views()
        self.assertEqual([v["observations"] for v in candidates], [2, 1])
        self.assertAlmostEqual(candidates[0]["bearing_deg"], 7.02, places=2)
        self.assertAlmostEqual(abs(candidates[1]["bearing_deg"]), 180)
        self.assertIsNone(
            self.store.registered_direction("A", "current", "服务台", self.pose)
        )
        self.assertIsNone(self.store.hint("A", "current", "服务台", self.pose))

    def test_consensus_handles_circular_angle_and_never_joins_far_apart_positions(self):
        self.visit("one", [-4, 0.1])
        self.visit("two", [-4, -0.1])
        cue = self.store.registered_direction("A", "current", "服务台", self.pose)
        self.assertEqual({**cue, "exact": True}, self.views()[0])
        self.visit("three", [-14, 0])
        self.assertEqual(len(self.views()), 1)
        self.assertEqual(self.views()[0]["observations"], 2)

    def test_observer_fallback_prefers_latest_view_and_skips_nearby_parking(self):
        self.visit("one", None, observers=[[0, -2], [0, 3]])
        self.visit("two", [0.01, 0], observers=[[-5, 0]])
        self.assertEqual([v["bearing_deg"] for v in self.views()], [-90])
        self.assertEqual(self.views(pose=Pose(1, 2, math.nan)), [])

    def test_preserve_modifiers_and_support_unqualified_history(self):
        self.visit("one", [3, -1], "去木柱旁的红色展架")
        self.visit("two", [0, 2], "前往红色展架")
        self.visit("three", [-3, -1], "去白色大门旁边的红色展架")
        cues = self.views("去白门旁的红色展架附近")
        self.assertEqual([v["exact"] for v in cues], [True, False])
        self.assertEqual(cues[1]["bearing_deg"], 90)
        self.assertEqual(len(self.views("去红色展架")), 3)
        self.assertEqual(len(self.views("去展架")), 3)
        self.assertEqual(self.views("去蓝色展架"), [])
        self.assertEqual(self.views("去白门"), [])

    def test_phrases_with_repeated_noun_are_weak_search_hints(self):
        self.visit("one", [2, 1], "去图书展台的图书")
        self.visit("two", [0, -2], "去图书展台的椅子")
        self.assertEqual([v["exact"] for v in self.views("去图书展台")], [False])

    def test_rejected_excluded_cross_site_or_weak_matches_never_vote(self):
        self.visit("other", [4, 1], site="B")
        self.visit("current", [4, 1])
        self.visit("weak", [4, 1], pairs=2)
        self.visit("collision", [4, 1])
        self.visit("excluded", [4, 1])
        self.visit("rejected", [4, 1])
        self.visit("bad", [None, 4])
        self.visit("nan", [math.nan, 3])
        self.store.reject_visit("A", "rejected", 0, 0, "wrong")
        for name, key in (("collision", "collision"), ("excluded", "exclude_learning")):
            self.db.db.execute(
                "INSERT INTO assessments VALUES(?,?,?)",
                ("A", name, json.dumps({key: True})),
            )
        self.assertEqual(self.views(), [])
