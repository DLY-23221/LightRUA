"""No network or hardware. Hold a decision open across a real ownership change."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import httpx

import adapters
from live import Live, Run
from planner import Journey


class DecisionBoundary(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        self.r = r = c.worker = Run(c)
        r.j = Journey([{"kind": "go", "goal": goal} for goal in ("门", "窗")], 4)
        r.bind_step()
        r.note_observation(
            {
                "semantic": True,
                "target_visible": True,
                "target_consistent": True,
                "target_identity": "银色门",
            },
            False,
        )

    def test_home_is_a_viewpoint_and_does_not_inherit_previous_object_attributes(self):
        r = self.r
        r.j.steps[1] = {"kind": "return", "goal": "返回起点"}
        r.j.index = 1
        ctx = {"step": 1, "home": 4, "bound_destination": 4, "visited": [("门", 5)]}
        info = r.semantic_session(ctx)
        self.assertEqual(info["target"], "本次出发位置 · 地点 4")
        self.assertEqual(info["observations"], [])
        self.assertEqual(info["visited"], [5])
        self.assertEqual(r.observations[-1]["appearance"], "银色门")
        self.assertNotIn("target", r.semantic_session(dict(ctx, bound_destination=8)))

    def test_history_is_not_aliased_to_a_prompt_or_a_resumed_worker(self):
        r = self.r
        session = r.semantic_session({})
        session["observations"][-1]["appearance"] = "bad"
        self.assertEqual(r.observations[-1]["appearance"], "银色门")
        resumed = Run(self.c, r)
        r.observations[-1]["appearance"] = "late"
        self.assertEqual(resumed.observations[-1]["appearance"], "银色门")
        self.assertFalse(resumed.calls_in_flight)

    def test_usage_payload_and_result_belong_to_one_attempt(self):
        r = self.r
        ctx = {"references": [{"key": 1}]}
        prior = adapters.usage.set({"input_tokens": 10})
        self.addCleanup(adapters.usage.reset, prior)

        def respond(name, context, photos):
            self.assertIsNone(adapters.usage.get())
            adapters.usage.set({"input_tokens": 12})
            context["session"]["observations"][0]["appearance"] = "edited"
            context["references"][0]["key"] = 2
            return {"result": {"visit": False}}

        with patch("live.decide", side_effect=respond):
            answer = r.ask_once("observe", ctx, [])
        answer["result"]["visit"] = True
        self.assertEqual(adapters.usage.get(), {"input_tokens": 10})
        self.assertEqual(ctx["references"][0]["key"], 1)
        self.assertEqual(r.observations[-1]["appearance"], "银色门")
        events = self.c.db.events(r.site, r.trail.id)
        event = next(e for e in events if e["kind"] == "cloud")
        self.assertEqual(event["usage"], {"input_tokens": 12})
        self.assertEqual(event["candidates"], [{"key": 1}])
        self.assertFalse(event["answer"]["result"]["visit"])

    def blocked_call(self, failure):
        r, c = self.r, self.c
        entered, release = Event(), Event()

        def hold(*args):
            entered.set()
            release.wait(2)
            if failure:
                raise httpx.ReadTimeout("private")
            return {"result": "obsolete"}

        with (
            ThreadPoolExecutor(1) as pool,
            patch("live.decide", side_effect=hold) as api,
            patch("live.time.sleep"),
        ):
            future = pool.submit(r.ask, "observe", {}, [])
            self.assertTrue(entered.wait(1))
            with c.lock:
                r.j.index += 1
                r.bind_step()
                self.r.telemetry.cloud.update(model="fresh", ms=321)
            release.set()
            with self.assertRaises(InterruptedError):
                future.result(2)
            api.assert_called_once()
        self.assertEqual((self.r.telemetry.cloud["model"], self.r.telemetry.cloud["ms"]), ("fresh", 321))
        self.assertFalse(r.calls_in_flight)
        r.flush()
        events = c.db.events(r.site, r.trail.id)
        calls = [e for e in events if e["kind"].startswith("cloud")]
        self.assertEqual([e["kind"] for e in calls], ["cloud_start", "cloud_cancel"])
        self.assertEqual(calls[0]["call_id"], calls[1]["call_id"])
        self.assertNotIn("obsolete", str(events))
        self.assertNotIn("private", str(events))

    def test_transition_discards_success(self):
        self.blocked_call(False)

    def test_foreground_odometry_change_reaches_link_recovery(self):
        c, r = self.c, self.r
        track = c.feedback.track
        c.feedback.trip = track.generation

        def replace(*args):
            track.generation += 1
            raise httpx.ReadTimeout("obsolete")

        with (
            patch("live.link_up", return_value=True),
            patch.object(c, "hold_link", return_value=True) as hold,
            patch("live.decide", side_effect=replace) as call,
            patch.object(r, "execute", side_effect=lambda: r.ask("observe", {}, [])),
        ):
            r.run_mission()
        call.assert_called_once()
        hold.assert_called_once_with("底盘反馈中断")
        self.assertFalse(r.calls_in_flight)

    def test_background_odometry_change_cannot_suspend_or_veto_foreground(self):
        c, r = self.c, self.r
        self.r.telemetry.cloud.update(model="foreground")

        def replace(*args):
            with c.lock:
                c.feedback.track.generation += 1
            return {"action": "stop"}

        with (
            patch.object(c, "hold_link") as hold,
            patch("live.decide", side_effect=replace),
        ):
            veto = r.start_review("tracking", "follow", b"thumb")
            r.review_thread.join(2)
        self.assertFalse(r.review_thread.is_alive())
        self.assertFalse(veto.is_set())
        self.assertEqual(self.r.telemetry.cloud["model"], "foreground")
        self.assertFalse(r.calls_in_flight)
        hold.assert_not_called()

    def test_preview_is_independent_of_odometry(self):
        c = self.c
        c.driving = False
        r = c.worker = Run(c)

        def replace(*args):
            c.feedback.track.generation += 1
            return {"ok": True}

        with patch("live.decide", side_effect=replace):
            self.assertTrue(r.ask("plan", {}, [])["ok"])

    def test_transition_discards_error_and_retries(self):
        self.blocked_call(True)

    def test_transition_during_backoff_does_not_resend_prior_goal(self):
        r = self.r
        with (
            patch("live.decide", side_effect=httpx.ReadTimeout("private")) as api,
            patch("live.time.sleep", side_effect=lambda _: setattr(r.j, "index", 1)),
        ):
            with self.assertRaises(InterruptedError):
                r.ask("observe", {}, [])
            api.assert_called_once()

    def test_delayed_review_does_not_veto_another_episode(self):
        r = self.r
        entered, release = Event(), Event()

        def hold(*args):
            entered.set()
            release.wait(2)
            raise httpx.ReadTimeout("private")

        with patch("live.decide", side_effect=hold):
            veto = r.start_review("tracking", "follow", b"thumb")
            self.assertTrue(entered.wait(1))
            with self.c.lock:
                r.handoff.sequence += 1
                self.r.telemetry.cloud.update(model="fresh")
            release.set()
            r.review_thread.join(2)
            self.assertFalse(r.review_thread.is_alive())
        self.assertFalse(veto.is_set())
        self.assertEqual(self.r.telemetry.cloud["model"], "fresh")
