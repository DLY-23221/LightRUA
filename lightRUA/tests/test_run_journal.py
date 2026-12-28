"""Exercise in-memory recording only. No controller, network or SDK calls."""

import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.c = Live(":memory:")
        self.addCleanup(self.c.close)
        self.c.active = self.c.driving = self.c.authorized = True
        self.r = Run(self.c)
        self.r.j = Journey([{"kind": "go", "goal": "门"}], 5)

    def events(self):
        return self.c.db.events(self.r.site, self.r.trail.id)

    def images(self):
        return self.c.db.db.execute("select count(*) from run_rgb").fetchone()[0]

    def test_answer_and_diagnostics_are_point_in_time(self):
        r = self.r
        answer = {"targets": [{"x": 420}]}
        r.record("cloud", answer=answer)
        r.record(
            "progress_check", state="approaching", travel_m=2, coverage_window=answer
        )
        answer["targets"][0]["x"] = 800
        self.assertEqual(r.diagnostics["coverage_window"]["targets"][0]["x"], 420)
        r.diagnostics["coverage_window"]["targets"].clear()
        r.flush()
        cloud, progress = self.events()[-2:]
        self.assertEqual(cloud["answer"]["targets"][0]["x"], 420)
        self.assertEqual(progress["coverage_window"], cloud["answer"])

    def test_checkpoint_survives_goal_rewrite_before_flush(self):
        r = self.r
        r.j.steps[0]["candidates"] = [2]
        r.j.descriptions[2] = "first"
        with patch.object(r, "flush"):
            r.checkpoint()
        r.j.steps[0]["candidates"].append(3)
        r.j.descriptions[2] = "second"
        r.flush()
        cp = self.events()[-1]
        self.assertEqual(cp["remaining"][0]["candidates"], [2])
        self.assertEqual(cp["descriptions"], {"2": "first"})

    def test_image_failure_rolls_back_events_then_retries_once(self):
        r, db = self.r, self.c.db.db
        db.execute("""create trigger reject_photo before insert on run_rgb
                     begin select raise(abort, 'busy'); end""")
        r.sample_image(1, adapters.sample(), "vlnce")
        r.record("prediction", stamp=1)
        r.flush()
        self.assertEqual(self.events(), [])
        self.assertEqual(self.images(), 0)
        db.execute("drop trigger reject_photo")
        r.flush()
        r.flush()
        self.assertEqual([e["kind"] for e in self.events()], ["start", "prediction"])
        self.assertEqual(self.images(), 1)

    def test_frame_only_batch_and_tracking_exclusion(self):
        r = self.r
        r.flush()
        r.sample_image(1, adapters.sample(), "vlnce")
        r.sample_image(2, adapters.sample(), "tracking")
        r.flush()
        self.assertEqual(self.images(), 1)

    def test_frame_is_not_attached_to_replacement_goal_during_encoding(self):
        r = self.r
        r.bind_step()
        r.watch_visual = True

        def rebind(_):
            r.j.current["goal"] = "新目标"
            r.bind_step()
            return b"stale"

        with patch("run_journal.archive_thumb", side_effect=rebind):
            self.assertIsNone(r.sample_image(2, b"jpeg", "vlnce"))
        self.assertFalse(r.pending_rgb)
        self.assertFalse(r.leg_frames)

    def test_consumer_snapshot_is_not_a_mutable_view(self):
        r = self.r
        r.record("search_choice", source="map", degrees=20)
        old = r.journal.snapshot()
        old["choice"]["degrees"] = 30
        self.assertEqual(r.diagnostics["choice"]["degrees"], 20)
        r.bind_step()
        self.assertNotIn("choice", r.diagnostics)

    def test_late_old_epoch_does_not_replace_live_verdict(self):
        r = self.r
        token = r.bind_step()
        r.handoff.cancel()
        r.j.current["goal"] = "椅子"
        current = r.bind_step()
        self.assertNotEqual(current.epoch, token.epoch)
        r.record("execution_resolution", goal_epoch=token.epoch, status="replan")
        self.assertNotIn("verdict", r.diagnostics)
        r.flush()
        self.assertEqual(self.events()[-1]["goal_epoch"], token.epoch)

    def test_late_report_from_other_step_cannot_become_live_verdict(self):
        r = self.r
        token = r.bind_step()
        r.journal.record("execution_resolution", 1, {"status": "verified"}, token)
        self.assertNotIn("verdict", r.journal.snapshot())
        self.assertEqual(r.pending[-1]["step"], 1)
