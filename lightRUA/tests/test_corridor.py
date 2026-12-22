import unittest

from navigation import Executive, corridor_check
from planner import approach_relation, bind_approach


class CorridorTests(unittest.TestCase):
    def obs(self, x, side="ramp_on_left"):
        return dict(
            action="navigate",
            near_ramp=True,
            clear_leg=True,
            target_visible=True,
            aim_x=x,
            ramp_path=side,
        )

    def test_b42c6d0f_side_ramp_does_not_force_turn_vote(self):
        ex = Executive()
        ex.enter(1, dict(kind="go", goal="灭火器"))
        for i, x in enumerate((520, 600, 550)):
            obs = corridor_check(
                self.obs(x),
                dict(visible=True, near_ramp=True, ramp_path="ramp_on_left"),
            )
            self.assertIsNone(ex.visual_issue(obs, i + 1))

    def test_blocked_uncertain_or_disagreeing_never_pass(self):
        for a, b in [
            ("blocked", "ramp_on_left"),
            ("ramp_on_left", "blocked"),
            ("ramp_on_left", "unknown"),
            ("ramp_on_left", "ramp_on_right"),
        ]:
            obs = corridor_check(
                self.obs(520, a), dict(visible=True, near_ramp=True, ramp_path=b)
            )
            ex = Executive()
            ex.enter(1, dict(kind="go", goal="灭火器"))
            self.assertTrue(ex.visual_issue(obs, 2))

    def test_preserve_landmark_and_side_in_local_instruction(self):
        self.assertEqual(
            approach_relation(
                "前往白色大门左侧的红色灭火器附近，沿平坦空地行走，不穿门"
            ),
            ("白色大门", "left", "红色灭火器"),
        )
        obs = dict(
            self.obs(520),
            object_en="red fire extinguisher",
            reference_en="white door",
            target_x=490,
            instruction="Walk straight ahead and stop.",
        )
        self.assertIn("left", bind_approach(obs, "left")["instruction"])

    def test_side_and_none_need_second_explicit_side_on_same_corridor(self):
        from navigation import disputed_side

        for first, second in (("none", "ramp_on_left"), ("ramp_on_right", "none")):
            side = second if first == "none" else first
            obs = dict(self.obs(600, first), near_ramp=first != "none")
            proof = dict(visible=True, near_ramp=second != "none", ramp_path=second)
            self.assertEqual(disputed_side(obs, proof), side)
            self.assertFalse(corridor_check(obs, proof)["clear_leg"])
            for vote in ("unknown", "blocked", "none", "ramp_on_left", "ramp_on_right"):
                third = dict(visible=True, ramp_path=vote, near_ramp=vote != "none")
                result = corridor_check(obs, proof, third)
                self.assertEqual(result["clear_leg"], vote == side)
                if vote == side:
                    self.assertTrue(result["side_verified"])
                    self.assertTrue(result["near_ramp"])
                    self.assertEqual(result["ramp_path"], side)
                self.assertFalse(
                    corridor_check(obs, proof, dict(third, visible=False))["clear_leg"]
                )

    def test_no_vote_can_override_block_or_opposite_sides(self):
        from navigation import disputed_side

        for path in ("blocked", "unknown", "ramp_on_right"):
            obs = self.obs(620, path)
            proof = dict(visible=True, near_ramp=True, ramp_path="ramp_on_left")
            self.assertIsNone(disputed_side(obs, proof))
            self.assertFalse(corridor_check(obs, proof, proof)["clear_leg"])
