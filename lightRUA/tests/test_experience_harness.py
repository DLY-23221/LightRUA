"""Cross-run recovery evidence. Uses the production journal path and an in-memory DB."""

import math
import os
import unittest
from unittest.mock import patch

import experience
from atlas import Transform
from planner import Places
from trail import Pose


class Evidence(unittest.TestCase):
    def setUp(self):
        self.places = Places(":memory:")
        self.addCleanup(self.places.close)
        self.db = self.places.db
        self.p = Pose(0, 0, 0)
        self.frames = {}

    @staticmethod
    def seen(goal="白门旁的红色灭火器", effect="new_view", stamp=1, **kw):
        return dict(
            dict(
                kind="recovery_evidence",
                step=1,
                goal_epoch=2,
                goal_generation=3,
                goal=goal,
                strategy="scan_left",
                effect=effect,
                stamp=stamp,
                visible=effect == "reacquired",
                origin=vars(Pose(0, 0, 0)),
                view=vars(Pose(0, 0, math.radians(35))),
                at=str(stamp),
            ),
            **kw,
        )

    @staticmethod
    def verified(**kw):
        return dict(
            dict(
                kind="verified",
                step=1,
                goal_epoch=2,
                goal_generation=3,
                task_kind="go",
                node=7,
                goal="白门旁的红色灭火器",
                at="3",
            ),
            **kw,
        )

    def trip(self, run, *events, start="0", end="4", site="s"):
        self.places.append_events(
            site,
            run,
            [
                dict(kind="start", at=start),
                dict(kind="request", speed=[0.2, 0, 0]),
                *events,
                dict(kind="finish", at=end, message="各段已通过视觉核验"),
            ],
        )
        self.frames[run] = Transform()

    def review(self, run, **kw):
        self.places.assess(
            "s",
            dict(
                dict(
                    run=run,
                    outcome="success",
                    collision=False,
                    interventions=0,
                    corrections=[],
                ),
                **kw,
            ),
        )

    def lessons(self, goal="前往右前方白门旁红色灭火器跟前"):
        return experience.reflection(self.db, "s", "now", goal)

    def scores(self, **kw):
        return experience.scores(
            self.db, "s", "now", "白门旁的红色灭火器", self.p, self.frames, **kw
        )

    def test_remembers_misses_without_registration_but_cannot_vote_for_motion(self):
        self.trip("a", self.seen(), self.seen(effect="reacquired", stamp=2))
        self.trip("b", self.seen(effect="failed"), self.verified())
        self.trip("other", self.seen(), site="t")
        self.frames.clear()
        self.assertEqual(self.scores(), ({}, {}))
        memo = self.lessons()
        self.assertEqual(set(memo["runs"]), {"a", "b"})
        self.assertEqual(
            [
                memo[k]
                for k in ("attempts", "unseen", "reacquired", "unverified", "failed")
            ],
            [3, 1, 1, 1, 1],
        )
        self.assertTrue(memo["focus"])
        for text in (
            "前往木柱旁红色灭火器",
            "红色灭火器",
            "前往白门左边红色灭火器",
            "",
        ):
            self.assertIsNone(self.lessons(text))

    def test_matches_instruction_variants_without_conflating_room_and_entrance(self):
        self.trip("a", self.seen(goal="自主探索寻找一间办公室，走到该办公室门口停下"))
        self.assertEqual(
            self.lessons("自主探索，找到一间办公室，走到其门口停下")["runs"], ["a"]
        )
        self.assertIsNone(self.lessons("进入办公室"))
        self.assertIsNone(self.lessons("走到办公室门外"))

    def test_missed_view_matched_against_scan_origin_not_current_yaw(self):
        self.trip("a", self.seen(), self.seen(stamp=2))
        self.p = Pose(0, 0, math.radians(35))
        self.assertEqual(self.scores(), ({}, {}))
        self.assertEqual(
            self.scores(baseline=0), ({"scan_left": -0.10}, {"scan_left": ["a"]})
        )
        self.frames["a"] = Transform(0, 0, math.radians(-70))
        self.assertEqual(
            self.scores(baseline=0), ({"scan_right": -0.10}, {"scan_right": ["a"]})
        )

    def test_only_last_successful_recovery_in_same_generation_receives_credit(self):
        for i, blocker in enumerate(
            [
                dict(kind="reference_rejected", step=1),
                dict(kind="replan", step=1),
                self.seen(effect="failed", stamp=2),
                dict(kind="instance_conflict", step=1),
                dict(kind="landmark_conflict", step=1),
            ]
        ):
            run = str(i)
            self.trip(run, self.seen(effect="reacquired"), blocker, self.verified())
            self.review(run)
            self.assertNotIn(
                "reacquired",
                [x["effect"] for x in experience.review(self.db, "s", run)],
            )
        self.trip(
            "reset", self.seen(effect="reacquired"), self.verified(goal_generation=4)
        )
        self.review("reset")
        self.assertFalse(experience.review(self.db, "s", "reset"))
        self.trip(
            "mismatch",
            self.seen(effect="reacquired", memory_id="obj_5"),
            self.verified(memory_id="obj_6"),
        )
        self.review("mismatch")
        self.assertFalse(experience.review(self.db, "s", "mismatch"))

    def test_labels_do_not_override_disrupted_or_inconsistent_records(self):
        for kind in (
            "feedback_fault",
            "link_wait",
            "goal_interrupted",
            "front_brake",
            "collision",
        ):
            self.trip(
                kind, self.seen(effect="reacquired"), self.verified(), dict(kind=kind)
            )
            self.review(kind)
            self.assertFalse(experience.review(self.db, "s", kind))
        self.trip(
            "contradiction",
            self.seen(effect="reacquired", visible=False),
            self.verified(),
        )
        self.review("contradiction")
        self.assertFalse(experience.review(self.db, "s", "contradiction"))

    def test_late_stop_revokes_even_previously_reviewed_positive(self):
        for run in ("a", "b"):
            self.trip(run, self.seen(effect="reacquired"), self.verified())
            self.review(run)
        self.assertGreater(self.scores()[0]["scan_left"], 0)
        self.places.note_late_stop("s", "a", 5)
        self.assertEqual(self.scores(), ({}, {}))
        self.assertEqual(experience.review(self.db, "s", "a"), [])

    def test_no_future_experience_replay_or_disabled_read(self):
        self.trip("a", self.seen())
        self.trip("overlap", self.seen(), end="7")
        self.trip("now", self.seen(), start="5", end="6")
        self.trip("later", self.seen(), start="8", end="9")
        self.assertEqual(self.lessons()["runs"], ["a"])
        self.assertEqual(self.scores()[1], {"scan_left": ["a"]})
        with patch.dict(os.environ, LIGHTRUA_LEARNING="0"):
            self.assertIsNone(self.lessons())
            self.assertEqual(self.scores(), ({}, {}))

    def test_negative_retrieval_respects_rejection_and_exclusion(self):
        self.trip("raw", self.seen(), dict(kind="feedback_fault"))
        self.trip("demo", self.seen())
        self.db.execute("insert into demos(site,run) values('s','demo')")
        self.trip("own", self.seen(), self.verified())
        self.assertEqual(self.lessons()["runs"], ["own"])
        for change in (
            dict(exclude_learning=True),
            dict(collision=True),
            dict(interventions=1),
            dict(outcome="wrong"),
        ):
            self.review("own", **change)
            self.assertIsNone(self.lessons())
            self.assertEqual(self.scores(), ({}, {}))
        self.review("own")
        self.assertIsNotNone(self.lessons())
        self.places.store.reject_visit("s", "own", 1, 7, "wrong")
        self.assertIsNone(self.lessons())

    def test_restart_failure_informs_observation_only(self):
        self.trip("x", self.seen(effect="failed", strategy="restart_leg"))
        self.assertEqual(self.lessons()["failed"], 1)
        self.assertEqual(self.scores(), ({}, {}))

    def test_no_observation_confirmation_through_a_later_retry(self):
        self.trip(
            "x",
            self.seen(effect="reacquired"),
            dict(kind="replan", step=1, at="2"),
            self.verified(),
        )
        self.assertEqual(self.lessons()["unverified"], 1)

    def test_rollup_is_bounded_and_misses_cannot_win_against_live_geometry(self):
        from harness import RecoveryHistory

        for n in range(6):
            self.trip(str(n), self.seen(), self.seen(stamp=2))
        self.assertEqual(len(self.lessons()["runs"]), 4)
        self.assertEqual(self.lessons()["attempts"], 8)
        priors, refs = self.scores()
        self.assertEqual(priors, {"scan_left": -0.2})
        self.assertEqual(len(set(refs["scan_left"])), 2)
        h = RecoveryHistory()
        options = ["scan_left", "scan_right", "retreat"]
        self.assertEqual(
            h.rank(0, self.p, 0, options, priors),
            ["scan_right", "scan_left", "retreat"],
        )
        h.seen(0, Pose(0, 0, math.radians(-35)))
        self.assertEqual(h.rank(0, self.p, 0, options, priors), options)


if __name__ == "__main__":
    unittest.main()
