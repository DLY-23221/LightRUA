"""Offline only. No DDS, websocket or model traffic."""

import json
import threading
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import httpx

import adapters
import live
import planner

photo = adapters.sample()
go = dict(kind="go", goal="到绿植附近")
nav_decision = dict(
    scene="大厅",
    match=0,
    action="navigate",
    instruction="Go to the plant.",
    evidence="仍在远处",
)


def tool(name, data):
    return dict(
        output=[dict(type="function_call", name=name, arguments=json.dumps(data))]
    )


class Routing(unittest.TestCase):
    def test_plan_observe_recall_and_review(self):
        with patch(
            "adapters.request_model",
            side_effect=[
                tool("plan", dict(steps=[go])),
                tool("observe", nav_decision),
                tool("observe", nav_decision),
                tool("review", dict(action="recheck")),
            ],
        ) as api:
            planner.decide("plan", {}, [photo])
            planner.decide("observe", dict(current=go), [photo])
            planner.decide("observe", dict(current=dict(kind="recall")), [photo])
            self.assertEqual(
                planner.decide("review", dict(current=go), [photo])["action"], "recheck"
            )
            plan, obs, recall, review = [c.args[0] for c in api.call_args_list]
            self.assertEqual(plan["model"], adapters.MODEL)
            self.assertEqual(recall["model"], adapters.MODEL)
            self.assertEqual(obs["model"], "qwen4-max")
            self.assertEqual(review["model"], obs["model"])
            self.assertEqual(obs["reasoning"], dict(effort="none"))
            self.assertEqual(plan["reasoning"], dict(effort="low"))
            self.assertLess(review["max_output_tokens"], obs["max_output_tokens"])

    def test_reuse_client(self):
        with (
            patch("adapters.provider._host", return_value="reuse.example.org"),
            patch("adapters.provider._key", return_value="fake"),
            patch("adapters.model_addresses", return_value=("192.0.2.9",)),
            patch("adapters.httpx.Client") as pool,
        ):
            self.addCleanup(adapters.close_clients)
            for name in ("plan", "observe"):
                adapters.request_model(dict(tools=[dict(name=name)]))
            self.assertEqual(pool.call_count, 1)
            self.assertEqual(pool.return_value.post.call_count, 2)
            for call in pool.return_value.post.call_args_list:
                self.assertEqual(call.kwargs["json"]["model"], "qwen4-max")
                self.assertEqual(call.kwargs["json"]["reasoning"], {"effort": "none"})
            self.assertLess(pool.return_value.post.call_args.kwargs["timeout"].read, 60)
            adapters.close_clients()
            pool.return_value.close.assert_called_once()

    def test_unavailable_max_never_falls_back(self):
        with live_fixture() as c:
            r = live.Run(c)
            exc = httpx.HTTPStatusError(
                "unsupported",
                request=httpx.Request("POST", "https://test"),
                response=httpx.Response(404),
            )
            with patch("adapters.request_model", side_effect=exc) as api:
                with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
                    r.ask("observe", dict(current=go), [photo])
                self.assertEqual(api.call_count, 1)
                self.assertEqual(api.call_args.args[0]["model"], "qwen4-max")
                self.assertEqual(r.telemetry.calls, 1)


@contextmanager
def live_fixture():
    c = live.Live(":memory:")
    c.active = c.driving = True
    c.text = "去绿植附近"
    try:
        yield c
    finally:
        c.close()


class Session(unittest.TestCase):
    def simulate(self, c, task="vlnce", duration=7, frame_hook=None):
        r = live.Run(c)
        r.j = planner.Journey(
            [go if task == "vlnce" else dict(kind="follow", goal="红衣人")], None
        )
        if task == "tracking":
            r.person = dict(goal="红衣人", image=photo, last=1)
        r.reference = photo
        nav = MagicMock()
        clock = MagicMock()
        now = 0
        clock.monotonic.side_effect = lambda: now

        def frame():
            nonlocal now
            now += 0.25
            if frame_hook:
                frame_hook(now)
            return now, photo

        def predict(*args):
            return dict(speed=[0.42, 0, 0], stop=now >= duration, visible=True, ms=245)

        nav.step.side_effect = predict
        with (
            patch("live.time", clock),
            patch.object(c.engines, "open", return_value=nav) as op,
            patch.object(r, "frame", side_effect=frame),
            patch.object(r, "emit") as emit,
            patch.object(r, "wait_authorization"),
            patch.object(r, "brake") as brake,
        ):
            emit.side_effect = lambda *_, path=None: setattr(r, "sent", True)
            r.segment(task, "Walk to plant.")
            self.assertEqual(op.call_count, 1)
            nav.close.assert_called_once()
            self.assertGreaterEqual(brake.call_count, 1)
            return now, emit.call_count, r

    def test_stop_ends_single_session_without_3s_reset(self):
        with live_fixture() as c, patch("live.decide") as cloud:
            elapsed, count, r = self.simulate(c)
            self.assertEqual(r.stops, 1)
            self.assertEqual(
                count, 24
            )  # first frame verifies the view, two more warm the session
            self.assertEqual(r.telemetry.predictions, 27)
            cloud.assert_not_called()

    def test_tracking_keeps_history_beyond_eight_seconds(self):
        with (
            live_fixture() as c,
            patch("live.decide", return_value=dict(action="continue")),
        ):
            elapsed, count, r = self.simulate(c, "tracking", duration=100)
            self.assertGreater(elapsed, 8)
            self.assertLessEqual(elapsed, 24.25)
            self.assertEqual(c.first, r.person)
            self.assertIsNot(c.first, r.person)

    def test_short_walk_still_bounded(self):
        with live_fixture() as c, patch("live.decide") as cloud:
            c.text = "往前走一小段然后停下"
            elapsed, _, _ = self.simulate(c, duration=50)
            self.assertLessEqual(elapsed, 3.25)
            cloud.assert_not_called()

    def test_changed_scene_does_not_interrupt_lightnav_or_start_other_inference(self):
        with (
            live_fixture() as c,
            patch("live.different", side_effect=[False, True]) as compare,
            patch("live.decide", side_effect=AssertionError("cloud")) as cloud,
            patch.object(c.vision, "match", side_effect=AssertionError("gallery")),
            patch.object(
                c.vision, "landmark_support", side_effect=AssertionError("local")
            ),
        ):
            elapsed, count, r = self.simulate(c, duration=25)
            self.assertEqual(elapsed, 25)
            self.assertEqual(compare.call_count, 1)
            self.assertEqual(r.stops, 1)
            self.assertFalse(r.j.done)
            self.assertEqual(count, 96)
            self.assertEqual(r.telemetry.calls, 0)
            cloud.assert_not_called()

    def test_cancel_during_long_episode_revokes_next_command(self):
        with live_fixture() as c, patch("live.decide") as cloud:

            def cancel(now):
                if now >= 15:
                    c.finish("取消")

            with self.assertRaises(InterruptedError):
                self.simulate(c, duration=25, frame_hook=cancel)
            self.assertEqual(c.status, "取消")
            cloud.assert_not_called()

    def test_ordinary_observation_uses_only_relevant_refs(self):
        with live_fixture() as c:
            r = live.Run(c)
            r.j = planner.Journey([go], 1)
            for k in range(10):
                c.db.save(c.site, str(k), photo)
            r.here = 1
            with (
                patch.object(r, "frame", return_value=(1, photo)),
                patch.object(r, "ask", return_value=nav_decision) as ask,
            ):
                r.observe(None)
            ids = [ref["id"] for ref in ask.call_args.args[1]["references"]]
            self.assertIn(1, ids)
            self.assertLessEqual(len(ids), 2)

    def test_stationary_feedback_during_demand_returns_for_review(self):
        with live_fixture() as c, patch("live.decide") as api:

            def feed(now):
                c.feedback.command_since = 0.5
                c.feedback.track.rows.append(dict(t=now, x=0, y=0, yaw=0))

            elapsed, _, r = self.simulate(c, duration=100, frame_hook=feed)
            self.assertGreater(elapsed, 3)
            self.assertLess(elapsed, 6)
            self.assertIn("进展", c.status)
            api.assert_not_called()

    def test_cancel_during_pending_stop_drops_next_observation(self):
        with live_fixture() as c:
            c.feedback.expected_stop = 1
            r = live.Run(c)
            r.j = planner.Journey([go], 1)
            with (
                patch("live.time.sleep", side_effect=lambda _: c.finish("已取消")),
                patch.object(r, "observe", side_effect=AssertionError) as observe,
            ):
                with self.assertRaises(InterruptedError):
                    r.execute()
                observe.assert_not_called()

    def test_tracking_failed_background_review_cannot_issue_or_extend_a_command(self):
        with (
            live_fixture() as c,
            patch("live.different", side_effect=[False, True]),
            patch("live.decide", side_effect=httpx.ReadTimeout("timeout")),
        ):

            def wait_for_response(now):
                if now > 4:
                    threading.Event().wait(0.002)

            elapsed, _, r = self.simulate(
                c, task="tracking", duration=50, frame_hook=wait_for_response
            )
            self.assertLess(elapsed, 16)
            self.assertEqual(r.telemetry.calls, 1)
            self.assertEqual(r.j.index, 0)


class Network(unittest.TestCase):
    def test_recent_working_address_survives_transient_dns_failure(self):
        host = "cache.example.org"
        addresses = ("192.0.2.40", "192.0.2.41")
        with (
            patch.dict(adapters._routes, {host: (120, addresses)}),
            patch("adapters.provider._host", return_value=host),
            patch("adapters.provider._key", return_value="test"),
            patch("adapters.pooled_client") as client,
            patch("adapters.monotonic", return_value=100) as clock,
            patch("adapters.socket.getaddrinfo", side_effect=OSError),
        ):
            payload = dict(tools=[dict(name="observe")])
            adapters.request_model(payload)
            clock.return_value = 130
            self.assertEqual(adapters.model_addresses(host)[0], addresses[0])
            client.return_value.post.side_effect = httpx.ConnectError("failed")
            with self.assertRaises(httpx.ConnectError):
                adapters.request_model(payload)
            with self.assertRaises(httpx.ConnectError):
                adapters.model_addresses(host)

    def test_bounded_dns_single_lookup(self):
        started = threading.Event()
        release = threading.Event()
        host = "slow.example.org"

        def delay(*args):
            started.set()
            release.wait(1)
            return [(2, 1, 6, "", ("192.0.2.40", 443))]

        with patch("adapters.socket.getaddrinfo", side_effect=delay) as dns:
            try:
                with self.assertRaises(httpx.ConnectTimeout):
                    adapters.model_addresses(host, wait=0.02)
                self.assertTrue(started.wait(0.1))
            finally:
                release.set()
            self.assertEqual(adapters.model_addresses(host), ("192.0.2.40",))
            dns.assert_called_once()


class SlowInference(unittest.TestCase):
    def replay(self, c, task, delays, stop_at=None, cancel=False, slow_dispatch=False):
        clock = MagicMock()
        now = 100
        clock.monotonic.side_effect = lambda: now
        c.authorized = True
        c.owner = "tab"
        c.motor = MagicMock()
        self.motor = c.motor
        self.r = c.worker = r = live.Run(c)
        r.j = planner.Journey([go], 1)
        r.person = dict(image=photo, goal="红衣人") if task == "tracking" else None
        it = iter(delays)
        nav = MagicMock()

        def frame():
            nonlocal now
            if nav.step.call_count == len(delays):
                c.command("stop", "tab")
                r.check()
            now += 0.1
            return now, photo

        def predict(*args):
            nonlocal now
            now += next(it)
            c.last_beat = now
            n = nav.step.call_count
            return dict(speed=[n * 0.01, 0, 0], ms=320, stop=n == stop_at, visible=True)

        nav.step.side_effect = predict
        validate = live.checked_velocity

        def check_speed(speed):
            nonlocal now
            if slow_dispatch and speed[0] == 0.04:
                now += 0.09
            return validate(speed)

        def settle():
            if cancel:
                c.command("stop", "tab")
                r.check()

        def execute():
            r.segment(task, "Go")
            # This fixture replaces the mission loop, including its final
            # observations. An unfinished Journey would be resumable by design.
            if stop_at and nav.step.call_count == stop_at:
                r.j.confirm(2, now)
                r.j.confirm(2, now + 0.1)
            return "模拟结束"

        with (
            patch("live.checked_velocity", side_effect=check_speed),
            patch("live.time", clock),
            patch.object(c.engines, "open", return_value=nav) as op,
            patch.object(r, "frame", side_effect=frame),
            patch.object(r, "wait_authorization") as auth,
            patch.object(r, "await_stop", side_effect=settle),
            patch.object(c.feedback, "sending"),
        ):
            with patch.object(r, "execute", side_effect=execute):
                r.run()
            self.assertEqual(op.call_count, 1)
            self.assertEqual(auth.call_count, 1)
            nav.close.assert_called_once()

    def test_delay_discards_only_expired_result_and_reuses_session(self):
        with live_fixture() as c:
            self.replay(c, "vlnce", [0.1, 0.1, 0.1, 0.78, 0.1, 0.1], stop_at=6)
            self.assertFalse(c.paused)
            self.assertEqual(self.r.telemetry.predictions, 6)
            self.assertEqual(
                [call.args[0][0] for call in self.motor.send.call_args_list],
                [0.03, 0, 0.05, 0],
            )
            self.assertEqual(c.snapshot("x")["skipped"], 1)
            self.assertTrue(any("780" in line for line in c.log))

    def test_stop_during_recovery_revokes_task(self):
        with live_fixture() as c:
            self.replay(c, "vlnce", [0.1, 0.1, 0.8], cancel=True)
            self.assertEqual(c.status, "已停止")
            self.assertFalse(c.active or c.authorized or c.paused)

    def test_tracking_reacquires_visibility_after_delay(self):
        with live_fixture() as c:
            self.replay(c, "tracking", [0.1, 0.1, 0.8, 0.1, 0.1])
            self.assertEqual(
                [
                    call.args[0][0]
                    for call in self.motor.send.call_args_list
                    if any(call.args[0])
                ],
                [0.02, 0.05],
            )
            self.assertFalse(c.paused)

    def test_frame_expires_between_inference_and_dispatch(self):
        with live_fixture() as c:
            self.replay(
                c,
                "vlnce",
                [0.1, 0.1, 0.1, 0.60, 0.1, 0.1],
                stop_at=6,
                slow_dispatch=True,
            )
            self.assertEqual(
                [call.args[0][0] for call in self.motor.send.call_args_list],
                [0.03, 0, 0.05, 0],
            )
            self.assertEqual(self.r.telemetry.skipped, 1)
            self.assertFalse(c.paused)
