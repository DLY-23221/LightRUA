"""Regression for 50a9e760 / 16471e71. No model or hardware I/O."""

import json
import unittest
from unittest.mock import patch

from jsonschema import ValidationError

from live import Live, Run
from planner import decide


def reply(**changes):
    data = dict(
        scene="绿植旁",
        match=0,
        action="navigate",
        instruction="Walk to the red fire extinguisher and stop.",
        evidence="门左边",
        aim_x=650,
        target_visible=True,
        clear_leg=True,
        near_ramp=False,
        ramp_path="none",
        ramp_evidence="地面平坦",
        target_identity="红色灭火器",
        target_consistent=True,
        target_x=690,
        base_y=515,
        exit_path="turn_only",
        object_en="red fire extinguisher",
        reference_en="white door",
    )
    data.update(changes)
    args = {k: v for k, v in data.items() if v is not None}
    return dict(
        output=[dict(type="function_call", name="observe", arguments=json.dumps(args))]
    )


class ObservationFormat(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        self.r = Run(c)
        self.landmark = dict(identity="白盆绿植", bearing_deg=-12)
        self.ctx = dict(
            current=dict(kind="go", goal="白色大门左侧的红色灭火器"),
            visual_leg=True,
            lock_landmark=True,
            exit_landmark=self.landmark,
            upcoming=[],
        )

    def test_reference_is_data_only_and_exact_echo_needs_no_retry(self):
        with patch(
            "adapters.request_model", return_value=reply(exit_landmark=self.landmark)
        ) as api:
            got = self.r.ask("observe", self.ctx, [])
        api.assert_called_once()
        self.assertNotIn("exit_landmark", got)
        self.assertEqual(got["exit_path"], "turn_only")
        self.assertIn("to the left of the white door", got["instruction"])
        payload = api.call_args.args[0]
        wire = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("exit_landmark", wire)
        self.assertIn("白盆绿植", wire)
        self.assertIn("-12", wire)
        self.assertIn("exit_path", payload["tools"][0]["parameters"]["required"])
        self.assertEqual(self.ctx["exit_landmark"], self.landmark)

    def test_no_implicit_clearance_or_motion_fields(self):
        for changes in [
            dict(exit_path=None),
            dict(exit_path="free"),
            dict(clear_leg=None),
            dict(ramp_path=None),
            dict(target_consistent=None),
            dict(exit_landmark={"identity": "白盆绿植", "speed": 1}),
            dict(move="ahead"),
            dict(exit_landmark=self.landmark, speed=1),
        ]:
            with (
                self.subTest(changes=changes),
                patch("adapters.request_model", return_value=reply(**changes)),
            ):
                with self.assertRaises(ValidationError):
                    decide("observe", self.ctx, [])

    def test_correction_identifies_both_errors_and_does_not_log_values(self):
        invalid = reply(
            exit_path=None, exit_landmark="private-response", target_consistent=None
        )
        with patch(
            "adapters.request_model", side_effect=[invalid, reply(exit_path="blocked")]
        ) as api:
            got = self.r.ask("observe", self.ctx, [])
        self.assertEqual(got["exit_path"], "blocked")
        self.assertEqual(api.call_count, 2)
        text = api.call_args.args[0]["input"][0]["content"][0]["text"]
        events = self.c.db.events(self.r.site, self.r.trail.id)
        event = next(e for e in events if e["kind"] == "cloud" and e["error"])
        for line in (text, event["validation"]):
            for item in (
                "缺少",
                "exit_path",
                "target_consistent",
                "多余",
                "exit_landmark",
            ):
                self.assertIn(item, line)
            self.assertNotIn("private-response", line)
        self.assertIsNone(event["answer"])

    def test_second_malformed_answer_reports_field_and_stays_stopped(self):
        with patch("adapters.request_model", return_value=reply(exit_path=None)) as api:
            with self.assertRaisesRegex(RuntimeError, "缺少.*exit_path"):
                self.r.ask("observe", self.ctx, [])
        self.assertEqual(api.call_count, 2)
        self.assertIsNone(self.c.motor)

    def test_prior_sighting_is_not_a_return_field(self):
        cue = dict(step=1, bearing_deg=-24, image_x=742)
        ctx = dict(
            self.ctx, prior_sighting=cue, map_hint=dict(observations=2, bearing_deg=-24)
        )
        with patch(
            "adapters.request_model",
            return_value=reply(
                prior_sighting=cue,
                instruction="Approach the red fire extinguisher and stop.",
            ),
        ) as api:
            got = self.r.ask("observe", ctx, [])
        api.assert_called_once()
        self.assertEqual(got["action"], "navigate")
        self.assertNotIn("prior_sighting", json.dumps(api.call_args.args[0]))
        with patch(
            "adapters.request_model",
            return_value=reply(prior_sighting=dict(cue, speed=1)),
        ):
            with self.assertRaises(ValidationError):
                decide("observe", ctx, [])
