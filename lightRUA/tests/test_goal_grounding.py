import unittest
import time
from unittest.mock import patch
from navigation import reference_conflict
import planner
import test_parked_goal

goal = "去往右前方白门旁红色灭火器跟前"


def candidate(**kw):
    obs = dict(
        target_visible=True,
        target_consistent=True,
        semantic=True,
        action="navigate",
        target_identity="红色圆柱灭火器位于白色门板右侧、紧贴白墙边的地面上，带蓝色软管和黄色标签。",
        evidence="可见灭火器",
        proximity="distant",
        target_x=431,
        base_y=925,
        target_box=[398, 481, 467, 932],
        match=0,
        goal_en="red fire extinguisher beside the white door",
        scene="走廊",
        aim_x=431,
        instruction="Walk to the fire extinguisher.",
    )
    return dict(obs, **kw)


class Reference(unittest.TestCase):
    def test_language(self):
        for phrase in [
            "白色门板右侧",
            "白门右边",
            "紧邻白色门框",
            "白色双开门旁",
            "白色门体附近",
        ]:
            self.assertIsNone(
                reference_conflict(
                    goal, candidate(target_identity="灭火器在" + phrase)
                ),
                phrase,
            )
        self.assertIsNone(
            reference_conflict(
                goal,
                candidate(
                    target_identity="蓝色软管、黄色标签的灭火器",
                    evidence="本体紧邻白色门板右侧",
                ),
            )
        )
        self.assertTrue(
            reference_conflict(goal, candidate(target_identity="黑色门板右侧的灭火器"))
        )
        self.assertTrue(
            reference_conflict(
                goal, candidate(target_identity="木柱下的另一个灭火器，远离白门")
            )
        )

    def test_relation_is_acquired_once(self):
        from navigation import Landmark

        lock = Landmark()
        obs = candidate(
            target_identity="红色圆柱灭火器，带蓝色软管、黄色标签，白门及绿植当前未清晰可见。"
        )
        self.assertTrue(lock.reference_issue(goal, obs))
        lock.accept(candidate(), None, 0, b"image")
        self.assertIsNone(lock.reference_issue(goal, obs))
        self.assertTrue(
            lock.reference_issue(
                goal, candidate(target_identity="与白门相距很远的另一只")
            )
        )
        self.assertTrue(
            lock.reference_issue(goal, candidate(target_identity="黑色门旁的灭火器"))
        )
        self.assertTrue(lock.reference_issue(goal, dict(obs, target_consistent=False)))

    def test_no_rejection_by_background(self):
        text, _ = planner.goal_observation(
            dict(current=dict(kind="go", goal=goal), locked_identity="灭火器")
        )
        self.assertNotIn("逐项核对", text)
        self.assertIn("出框", text)


class Execution(unittest.TestCase):
    def setUp(self):
        self.f = f = test_parked_goal.Parked()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.r
        r.stops = 1
        r.hint_pose = f.pose
        r.j.previous_place = r.j.start
        r.j.current["goal"] = goal
        r.executive.landmark.identity = r.executive.landmark.photo = None

    def test_stop_then_close_candidate_does_not_restart_or_reject(self):
        f = self.f
        r = f.r

        def ask(tool, ctx, images):
            if tool == "observe":
                return candidate()
            self.assertEqual(tool, "inspect_endpoint")
            self.assertTrue(ctx.get("identity_only"))
            return dict(
                same_visible=True, target_x=432, base_y=925, evidence="同一目标"
            )

        with (
            patch.object(r, "ask", side_effect=ask) as api,
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("movement")),
            patch.object(r, "recover_plan", side_effect=AssertionError("scan")),
        ):
            r.execute()
        self.assertTrue(r.j.done)
        self.assertEqual(api.call_count, 2)

    def test_mission_and_site_memory(self):
        r = self.f.r
        with patch.object(
            r.c.db.store,
            "lookup",
            return_value=dict(
                id="old", aliases=["白门旁灭火器"], visits=2, review_flag=False
            ),
        ):
            r.note_observation(candidate(), False)
            r.note_observation(candidate(target_identity="另一个灭火器"), True)
            ctx = r.semantic_session({})
        self.assertEqual(ctx["target"], "红色灭火器")
        self.assertEqual(ctx["prior_instance"]["id"], "old")
        self.assertIn("圆柱", str(ctx["observations"]))
        self.assertNotIn("另一个", str(ctx))
        self.assertNotIn("distant", str(ctx))
        with patch.object(r.c.db.store, "lookup", return_value=dict(review_flag=True)):
            self.assertNotIn("prior_instance", r.semantic_session({}))

    def test_locked_visible_goal(self):
        ctx = dict(current=dict(kind="go", goal=goal), locked_identity="红色灭火器")
        self.assertNotIn("door", planner.local_goal(candidate(), ctx)["instruction"])

    def test_no_promotion_on_noise(self):
        r = self.f.r
        with patch.object(self.f.track, "view", return_value={"still": True}):
            for kw in (
                dict(target_consistent=False),
                dict(base_y=490),
                dict(target_box=[]),
                dict(near_ramp=True),
            ):
                self.assertFalse(
                    r.foreground_stop(candidate(**kw), self.f.pose, 0, None)
                )

    def test_reference_semantics_beyond_regex_and_known_contradiction(self):
        from navigation import Landmark

        lock = Landmark()
        obs = candidate(
            target_identity="红色灭火器和浅色入口相贴", anchor_state="adjacent"
        )
        self.assertIsNone(lock.reference_issue(goal, obs))
        lock.accept(obs, None, 0, b"image")
        self.assertTrue(
            lock.reference_issue(goal, dict(obs, anchor_state="contradicted"))
        )
        self.assertTrue(
            lock.reference_issue(goal, dict(obs, target_identity="红色灭火器在黑门旁"))
        )
        self.assertTrue(lock.reference_issue(goal, dict(obs, anchor_state="ambiguous")))

    def test_prior_candidates_do_not_cross_site_or_include_rejected_history(self):
        r = self.f.r
        db = r.c.db.db
        for site, run in ((r.site, "a"), (r.site, "b"), (r.site, "c"), ("other", "d")):
            db.execute(
                "insert into object_visits values(?,?,0,?, ?,1,'null','[]','null',0,'')",
                (site, run, run, "白色大门旁的红色灭火器附近"),
            )
        db.execute(
            "insert into rejected_visits(site,run,step,node,reason) values(?,'b',0,1,'wrong')",
            (r.site,),
        )
        ctx = r.semantic_session({})
        self.assertNotIn("prior_instance", ctx)
        self.assertEqual({i["id"] for i in ctx["alternatives"]}, {"a", "c"})

    def test_reidentify_from_actual_sighting_only(self):
        from navigation import Landmark

        lock = Landmark()
        obs = candidate(target_identity="瓶身带蓝色软管", anchor_state="same_sighting")
        self.assertTrue(lock.reference_issue(goal, obs))
        self.assertIsNone(lock.reference_issue(goal, obs, prior_sighting=True))
        self.assertTrue(
            lock.reference_issue(
                goal, dict(obs, target_identity="黑门旁的瓶身"), prior_sighting=True
            )
        )

    def test_context_delivered_to_qwen_tool(self):
        import json

        r = self.f.r
        r.note_observation(candidate(), False)
        ctx = dict(
            current=r.j.current,
            goal_observation=True,
            track_instance=True,
            session={"step": 0},
        )

        def reply(body):
            s = json.dumps(body, ensure_ascii=False)
            self.assertIn("蓝色软管", s)
            self.assertIn('"anchor_state"', s)
            fields = candidate()
            fields["anchor_state"] = "adjacent"
            return dict(
                output=[
                    dict(
                        type="function_call",
                        name="observe",
                        arguments=json.dumps(fields, ensure_ascii=False),
                    )
                ]
            )

        with patch("adapters.request_model", side_effect=reply):
            obs = r.ask_once("observe", ctx, [self.f.pic])
        self.assertEqual(obs["anchor_state"], "adjacent")
        self.assertTrue(obs["target_visible"])

    def test_single_landmark_stop_uses_the_same_binding(self):
        self.f.r.j.previous_place = None
        self.test_stop_then_close_candidate_does_not_restart_or_reject()


class SmallObject(unittest.TestCase):
    setUp = Execution.setUp

    def test_close_low_object_after_translation(self):
        r = self.f.r
        r.j.current["goal"] = "寻找一辆小车，走到它跟前停下"
        r.stops = 0
        low = candidate(
            target_box=[613, 679, 724, 875],
            target_x=670,
            base_y=873,
            target_identity="小车",
        )
        with patch.object(self.f.track, "view", return_value={"still": True}):
            for change in [
                dict(target_consistent=False),
                dict(target_box=[663, 850, 679, 875]),
                dict(base_y=430),
            ]:
                self.assertFalse(
                    r.foreground_stop(dict(low, **change), self.f.pose, 0, None)
                )
            self.assertTrue(r.foreground_stop(low, self.f.pose, 0, None))

    def test_viewpoint_pair_without_prior_translation(self):
        from trail import Pose

        r = self.f.r
        r.j.current["goal"] = "寻找一辆小车，走到它跟前停下"
        r.j.previous_place = None
        r.stops = 0
        r.sent = False
        r.executive.translation_requested = False
        r.executive.landmark.accept(
            candidate(
                target_box=[192, 698, 314, 885],
                target_x=253,
                base_y=885,
                target_identity="小车",
            ),
            Pose(0, 0, -0.73),
            0,
            self.f.pic,
        )
        current = Pose(0.13, 0, 0.25)
        low = candidate(
            target_box=[613, 679, 724, 875],
            target_x=670,
            base_y=873,
            target_identity="小车",
        )
        with patch.object(self.f.track, "view", return_value={"still": True}):
            self.assertTrue(r.foreground_stop(low, current, 0, None))
            self.assertFalse(r.foreground_stop(low, Pose(0.13, 0, -0.8), 0, None))
            r.j.previous_place = r.j.start
            self.assertFalse(r.foreground_stop(low, current, 0, None))

    def test_doorway_stop_inspects_in_place_then_finishes(self):
        r = self.f.r
        f = self.f
        r.j.current["goal"] = "自主探索寻找一间会议室，走到该会议室门口停下"
        r.j.previous_place = None
        unknown = candidate(
            scene="中央偏左有黑框磨砂玻璃门洞",
            goal_en="a meeting room doorway",
            branches=[430, 610],
            target_visible=False,
            target_consistent=False,
            proximity="absent",
            base_y=0,
            target_x=500,
            target_box=[],
            target_identity="未知",
        )
        positive = dict(
            unknown,
            room_evidence="compatible",
            entry_side="outside",
            base_y=860,
            scene="门洞里有长会议桌和投影幕",
            target_identity="会议室入口",
        )

        def turn(deg):
            r.sent = False
            r.stops = 0
            r.reference = None

        with (
            patch.object(r, "ask", side_effect=[unknown, positive]) as ask,
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), f.pic)),
            patch("live.paired_pose", return_value=f.pose),
            patch.object(f.track, "view", return_value={"still": True}),
            patch.object(r, "segment", side_effect=AssertionError("crossing")),
            patch.object(r, "execute_turn", side_effect=turn) as pivot,
            patch.object(r, "recover_plan", side_effect=AssertionError("generic scan")),
        ):
            result = r.execute()
        self.assertTrue(r.j.done, result)
        self.assertEqual(ask.call_count, 2)
        pivot.assert_called_once()

    def test_unresolved_door_passes_to_replanner(self):
        r = self.f.r
        r.j.current["goal"] = "寻找一间会议室，走到其门口停下"
        r.entry_probe = (0, 0, self.f.pose, -36)
        r.executive.retries["入口侧视"] = 2
        obs = dict(action="ambiguous", entry_uncertain=True, evidence="门洞")
        with (
            patch.object(
                r, "observe", return_value=(obs, time.monotonic(), self.f.pic)
            ),
            patch.object(r, "segment", side_effect=AssertionError("crossing")),
            patch.object(r, "recover_plan", side_effect=InterruptedError("replan")),
            self.assertRaisesRegex(InterruptedError, "replan"),
        ):
            r.execute()
        self.assertFalse(r.j.done)
