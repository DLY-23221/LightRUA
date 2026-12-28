import time
import unittest
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey
from trail import Pose

SECOND = "从绿植立柱附近沿平坦空地前往右侧白色大门左侧的红色灭火器附近"
TARGET = "右侧白色大门左侧的红色灭火器附近"


class LandmarkProgress(unittest.TestCase):
    def setUp(self):
        c = self.c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = Run(c)
        c.worker = r
        self.photo = adapters.sample()
        plant = self.plant = c.db.save(c.site, "绿植立柱", self.photo)
        r.here = r.telemetry.current = plant
        r.j = Journey(
            [dict(kind="go", goal="绿植立柱"), dict(kind="go", goal=SECOND)], None
        )
        r.j.confirm(plant, 1)
        r.j.confirm(plant, 2)
        r.executive.note(1, 620, Pose(0, 0, 0), self.photo, c.feedback.track.generation)
        self.x = 0
        self.motions = []
        self.proofs = []
        self.views = []

    def simulate(self, actions, displacement=0, verdict="near"):
        r, c = self.r, self.c
        actions = iter(actions)

        def ask(name, ctx, images):
            if name == "inspect_view":
                return dict(visible=True, near_ramp=False)
            if name == "inspect_arrival":
                self.assertEqual(len(images), 1)
                self.proofs.append(ctx)
                return dict(proximity=verdict, evidence="地标与地面关系")
            self.views.append(ctx)
            act, match = next(actions, ("ambiguous", 0))
            return dict(
                action=act,
                match=match,
                scene="左侧绿植，前方白门",
                aim_x=500,
                evidence="绿植立柱已占据左侧近景，符合本段到达条件，远处白门旁红色灭火器只是下一目标。",
                instruction="Stop."
                if act == "arrived"
                else "Walk straight ahead and stop.",
                target_visible=True,
                near_ramp=False,
                clear_leg=True,
            )

        def move(*args):
            self.motions.append(args)
            self.x += displacement
            r.sent = True
            r.executive.translation_requested = True

        with (
            patch("live.paired_pose", side_effect=lambda *args: Pose(self.x, 0, 0)),
            patch.object(
                r, "frame", side_effect=lambda: (time.monotonic(), self.photo)
            ),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "segment", side_effect=move),
            patch.object(c.feedback.track, "view", return_value={"still": True}),
        ):
            return r.execute()

    def test_bcb2dc1a_two_plant_arrivals_cannot_finish_extinguisher(self):
        result = self.simulate([("arrived", self.plant)] * 3)
        self.assertFalse(self.r.j.done, result)
        self.assertEqual(self.r.j.index, 1)
        self.assertEqual(self.c.db.view(self.c.site)["nodes"][0]["name"], "绿植立柱")
        self.assertFalse(self.motions)
        self.assertFalse(self.proofs)
        self.assertIn("relocalize", self.views[1])
        self.assertEqual(self.views[0]["current"]["goal"], TARGET)
        self.assertIn("沿平坦空地", self.views[0]["departure_context"])

    def test_match_zero_and_odometry_noise_not_a_departure(self):
        self.simulate([("navigate", self.plant), ("arrived", 0), ("arrived", 0)], 0.02)
        self.assertFalse(self.r.j.done)
        self.assertEqual(len(self.c.db.view(self.c.site)["nodes"]), 1)

    def test_after_departure_still_cannot_overwrite_plant(self):
        self.simulate([("navigate", self.plant)] + [("arrived", self.plant)] * 3, 1.8)
        self.assertFalse(self.r.j.done)
        self.assertEqual(self.c.db.view(self.c.site)["nodes"][0]["name"], "绿植立柱")

    def test_visible_at_distance_is_not_near(self):
        self.simulate(
            [("navigate", self.plant), ("arrived", 0), ("arrived", 0)], 1.7, "distant"
        )
        self.assertFalse(self.r.j.done)
        self.assertTrue(self.proofs)
        self.assertEqual(self.proofs[0], dict(goal=TARGET))
        self.assertEqual(len(self.c.db.view(self.c.site)["nodes"]), 1)

    def test_ff6e3c66_first_goal_must_not_relabel_departure_after_rotation(self):
        r = self.r
        r.j = Journey(
            [dict(kind="go", goal="新展区"), dict(kind="help", goal="等待")], self.plant
        )
        r.executive.enter(0, r.j.current)
        r.executive.departure = (Pose(-4, 0, 0), self.c.feedback.track.generation)
        r.executive.translation_requested = True
        r.sent = False
        self.simulate([("arrived", self.plant), ("arrived", self.plant)])
        self.assertEqual(r.j.index, 1)
        self.assertEqual(r.j.start, self.plant)
        self.assertNotEqual(r.j.last, self.plant)

    def test_c7f5eb29_scan_after_travel_does_not_reuse_previous_node(self):
        # Alignment resets the narrow command flag before the first arrival.
        r = self.r
        r.executive.enter(1, r.j.current)
        r.executive.departure = (Pose(-2, 0, 0), self.c.feedback.track.generation)
        r.executive.translation_requested = True
        r.sent = False
        self.simulate([("arrived", 0), ("arrived", 0)])
        self.assertTrue(r.j.done)
        self.assertNotEqual(self.plant, r.j.last)

    def test_false_arrival_replans_and_real_arrival_uses_distinct_node(self):
        self.simulate(
            [
                ("arrived", self.plant),
                ("navigate", self.plant),
                ("arrived", 0),
                ("arrived", 0),
            ],
            1.6,
        )
        self.assertTrue(self.r.j.done)
        self.assertNotEqual(self.r.j.last, self.plant)
        self.assertEqual(len(self.motions), 1)
        self.assertEqual(len(self.proofs), 1)
        self.assertEqual(self.c.db.view(self.c.site)["nodes"][-1]["name"], TARGET)

    def test_journey_cannot_alias_last_go_as_next_go(self):
        j = self.r.j
        j.confirm(self.plant, 4)
        self.assertFalse(j.confirm(self.plant, 5))

    def test_revisit_resolves_only_destination_not_departure_clause(self):
        j = Journey(
            [
                dict(kind="go", goal="走到前方绿植立柱附近"),
                dict(kind="go", goal=SECOND),
                dict(kind="revisit", goal="绿植立柱"),
            ],
            None,
        )
        for station in (30, 31):
            j.confirm(station, 1)
            self.assertTrue(j.confirm(station, 2))
        self.assertEqual(j.destination(), 30)

    def test_return_does_not_turn_last_explored_goal_into_departure(self):
        j = Journey(
            [
                dict(kind="go", goal="绿植"),
                dict(kind="return", goal="起点"),
                dict(kind="go", goal="绿植"),
            ],
            23,
        )
        for station in (30, 23, 30):
            j.confirm(station, 1)
            self.assertTrue(j.confirm(station, 2))

    def test_next_leg_needs_its_own_motion_in_the_same_odometry_session(self):
        ex = self.r.executive
        ex.enter(0, dict(kind="go", goal="绿植立柱"))
        ex.translation_requested = True
        ex.enter(1, dict(kind="go", goal=SECOND))
        self.assertFalse(ex.left_previous(Pose(0, 0, 0), 7))
        self.assertFalse(ex.left_previous(Pose(2, 0, 0), 7))
        ex.translation_requested = True
        self.assertFalse(ex.left_previous(Pose(2, 0, 0), 8))
        self.assertTrue(ex.left_previous(Pose(2, 0, 0), 7))

    def test_observe_prompt_scopes_arrival_and_approach_to_active_landmark(self):
        from planner import decide

        with patch("adapters.request_model", side_effect=TimeoutError) as request:
            with self.assertRaises(TimeoutError):
                decide(
                    "observe",
                    dict(visual_leg=True, current=dict(kind="go", goal=TARGET)),
                    [self.photo],
                )
        rule = request.call_args.args[0]["tools"][0]["description"]
        self.assertNotIn("绿植或立柱", rule)
        self.assertIn("left_previous", rule)
        self.assertIn("目标本体、颜色和相对方位", rule)

    def test_approach_keeps_object_and_side_when_free_text_only_names_door(self):
        import json

        from planner import decide

        ctx = dict(visual_leg=True, current=dict(kind="go", goal=TARGET))
        obs = dict(
            action="navigate",
            scene="走廊",
            evidence="门边可见目标",
            match=30,
            aim_x=520,
            clear_leg=True,
            target_visible=True,
            near_ramp=False,
            instruction="Walk straight ahead to the white door and stop.",
            object_en="red fire extinguisher",
            reference_en="white door",
        )

        def observe():
            call = dict(type="function_call", name="observe", arguments=json.dumps(obs))
            with patch("adapters.request_model", return_value=dict(output=[call])):
                return decide("observe", ctx, [self.photo])

        self.assertIn(
            "red fire extinguisher to the left of the white door",
            observe()["instruction"],
        )
        ctx["current"]["goal"] = "白色大门右侧红色灭火器附近"
        self.assertIn("to the right of the white door", observe()["instruction"])
        obs.update(action="help", instruction="Stop.")
        self.assertEqual(observe()["instruction"], "Stop.")
        obs.update(
            action="navigate",
            object_en="white door",
            instruction="Walk straight ahead to the white door and stop.",
        )
        self.assertEqual(observe()["action"], "ambiguous")
