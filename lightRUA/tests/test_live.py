import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import adapters
import streams
from planner import Journey, Places, decide
from live import Live, TargetCheck
from motor_bridge import Watchdog, checked_velocity
from trail import Pose

photo = adapters.sample()


class StreamTests(unittest.TestCase):
    def test_frame(self):
        cam = streams.Camera()
        now = time.monotonic()
        cam.put(now, photo)
        self.assertEqual(cam.latest()[1], photo)
        with self.assertRaises(ValueError):
            cam.put(now + 0.1, b"fake")
        with self.assertRaises(ValueError):
            cam.put(now - 1, photo)
        with patch("streams.time.monotonic", return_value=now + 2):
            with self.assertRaises(RuntimeError):
                cam.latest()

    @patch("streams.embodiment", return_value={"base_type": "point_turn"})
    def test_lightnav(self, _profile):
        with patch("streams.connect") as connect:
            import json

            sock = connect.return_value

            def out(k, **kw):
                return json.dumps(dict(action=k, data=dict(rc=0, **kw)))

            sock.recv.side_effect = [
                out("login", task="vlnce", waypoint_dt_s=0.1, horizon=10),
                out("reset"),
                out("next", seq=0, actions={"actions": [[0.1, 0, 0]] * 10}, stop=False),
                out("next", seq=1, stop=True),
            ]
            nav = streams.Navigator("vlnce")
            self.assertAlmostEqual(nav.step(photo, "Go")["speed"][0], 0.3)
            self.assertEqual(nav.step(photo, "Go")["speed"], [0, 0, 0])
            nav.close()

    def test_mismatch(self):
        with patch("streams.connect") as connect:
            connect.return_value.recv.return_value = (
                '{"action":"login","data":{"rc":0,"task":"tracking"}}'
            )
            with self.assertRaises(RuntimeError):
                streams.Navigator("vlnce")
            connect.return_value.close.assert_called()


class Planning(unittest.TestCase):
    def test_places(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Places(Path(tmp) / "graph.db")
            a = db.save("lab", "入口", photo)
            b = db.save("lab", "转角", photo, a)
            c = db.save("lab", "会议室", photo, b)
            db.save("lab", "隔间", photo)
            self.assertEqual(db.path("lab", c, a), [b, a])
            self.assertEqual(db.path("lab", a, c), [b, c])
            self.assertFalse(db.path("other", a, c))
            self.assertTrue(db.photo("lab", a))
            self.assertFalse(db.photo("other", a))
            db.close()
            db = Places(Path(tmp) / "graph.db")
            self.assertEqual(len(db.view("lab")["nodes"]), 4)
            db.clear("lab")
            self.assertFalse(db.path("lab", a, c))
            self.assertFalse(db.view("lab")["nodes"])
            db.close()

    def test_confirm(self):
        j = Journey(
            [
                {"kind": "go", "goal": "会议室"},
                {"kind": "return", "goal": "起点"},
                {"kind": "revisit", "goal": "会议室"},
            ],
            10,
        )
        self.assertFalse(j.confirm(13, 1))
        self.assertFalse(j.confirm(13, 1))
        self.assertTrue(j.confirm(13, 2))
        self.assertEqual(j.destination(), 10)
        self.assertFalse(j.confirm(14, 3))
        self.assertFalse(j.confirm(10, 4))
        self.assertTrue(j.confirm(10, 5))
        self.assertEqual(j.destination(), 13)
        self.assertFalse(j.confirm(10, 6))
        self.assertFalse(j.confirm(13, 7))
        self.assertTrue(j.confirm(13, 8))
        self.assertTrue(j.done)

    def test_plan_tool(self):
        import json

        steps = [dict(kind="go", goal="经过走廊")]
        call = dict(
            type="function_call", name="plan", arguments=json.dumps(dict(steps=steps))
        )
        with patch("adapters.request_model", return_value={"output": [call]}):
            self.assertEqual(
                decide("plan", {"instruction": "走过走廊"}, [photo])["steps"], steps
            )
            call["name"] = "move"
            with self.assertRaises(ValueError):
                decide("plan", {}, [photo])

    def test_dns_keeps_tls_identity(self):
        self.addCleanup(adapters.close_clients)
        import socket

        with (
            patch(
                "socket.getaddrinfo",
                return_value=[(socket.AF_INET, 1, 6, "", ("192.0.2.5", 443))],
            ) as dns,
            patch("adapters.provider._host", return_value="example.org"),
            patch("adapters.provider._key", return_value="fake"),
            patch("adapters.httpx.Client") as client,
        ):
            adapters.request_model(dict(tools=[dict(name="plan")]))
            dns.assert_called_with(
                "example.org", 443, socket.AF_INET, socket.SOCK_STREAM
            )
            call = client.return_value.post.call_args
            self.assertTrue(call.args[0].startswith("https://192.0.2.5/"))
            self.assertEqual(call.kwargs["extensions"]["sni_hostname"], "example.org")
            self.assertEqual(call.kwargs["headers"]["Host"], "example.org")

    def test_model_address_reuse_and_failover(self):
        self.addCleanup(adapters.close_clients)
        import httpx

        hosts = [
            (2, 1, 6, "", (ip, 443)) for ip in ("192.0.2.6", "192.0.2.7", "192.0.2.8")
        ]
        with (
            patch("socket.getaddrinfo", return_value=hosts) as dns,
            patch("adapters.provider._host", return_value="api.example.org"),
            patch("adapters.provider._key", return_value="fake"),
            patch("adapters.httpx.Client") as client,
        ):
            post = client.return_value.post
            post.side_effect = [
                MagicMock(),
                httpx.ConnectTimeout("test"),
                httpx.ReadTimeout("test"),
                MagicMock(),
            ]
            data = dict(tools=[dict(name="observe")])
            adapters.request_model(data)
            with self.assertRaises(httpx.ConnectTimeout):
                adapters.request_model(data)
            with self.assertRaises(httpx.ReadTimeout):
                adapters.request_model(data)
            self.assertIn("192.0.2.7", post.call_args.args[0])
            adapters.request_model(data)
            self.assertEqual(dns.call_count, 1)
            self.assertIn("192.0.2.8", post.call_args.args[0])
            self.assertEqual(post.call_count, 4)


class Motion(unittest.TestCase):
    def test_deadman(self):
        sport = MagicMock()
        sport.StopMove.return_value = sport.Move.return_value = 0
        w = Watchdog(sport)
        w.apply(1, [0.1, 0, 0], 1.01)
        sport.Move.assert_called_once()
        w.expire(1.6)
        sport.StopMove.assert_not_called()
        w.expire(1.65)
        sport.StopMove.assert_called_once()
        w.apply(1, [0.1, 0, 0], 2)
        sport.Move.assert_called_once()
        with self.assertRaises(ValueError):
            checked_velocity([float("nan"), 0, 0])
        w.apply(3, [0.458, -0.003, 0.945], 3.01)
        sport.Move.assert_called_with(0.458, -0.003, 0.945)

    def test_continuous_predictions_and_explicit_stop(self):
        sport = MagicMock()
        sport.Move.return_value = sport.StopMove.return_value = 0
        w = Watchdog(sport)
        for stamp in (1, 1.44, 1.88, 2.30):
            w.apply(stamp, [0.45, 0, 0], stamp + 0.01)
        sport.StopMove.assert_not_called()
        w.apply(2.38, [0, 0, 0], 2.39)
        sport.StopMove.assert_called_once()
        w.expire(3)
        sport.StopMove.assert_called_once()

    def test_rejection(self):
        sport = MagicMock()
        sport.Move.return_value = -1
        sport.StopMove.return_value = 0
        w = Watchdog(sport)
        with self.assertRaises(RuntimeError):
            w.apply(1, [0.1, 0, 0], 1.1)
        sport.StopMove.assert_called_once()

    def test_loss(self):
        t = TargetCheck()
        self.assertFalse(t.accept(True, False, 0))
        self.assertTrue(t.accept(True, False, 0.3))
        self.assertFalse(t.accept(False, False, 0.4))
        self.assertFalse(t.accept(False, False, 3))
        self.assertTrue(t.search(3.5))
        self.assertFalse(t.accept(None, False, 4))
        self.assertFalse(t.search(10))
        self.assertFalse(t.accept(True, True, 10))

    def test_cancel(self):
        ctl = Live(":memory:")
        self.addCleanup(ctl.close)
        ctl.camera.put(time.monotonic(), photo)
        with patch(
            "live.decide", side_effect=lambda *args: ctl.command("stop", "tab") or {}
        ):
            with ctl.lock:
                ctl.command("preview", "tab", "去门口")
                worker = ctl.worker
            worker.join(2)
            self.assertFalse(worker.is_alive())
        self.assertFalse(ctl.active)
        self.assertEqual(ctl.status, "已停止")
        self.assertFalse(ctl.db.view(ctl.site)["nodes"])

    def test_disabled(self):
        ctl = Live(":memory:")
        self.addCleanup(ctl.close)
        ctl.camera.put(time.monotonic(), photo)
        with self.assertRaises(ValueError):
            ctl.command("drive", "tab", "去门口")
        self.assertFalse(ctl.active)


class Routine(unittest.TestCase):
    def setUp(self):
        self.c = Live(":memory:")
        self.addCleanup(self.c.close)
        self.c.camera.put(time.monotonic(), photo)

    def test_ambiguous(self):
        def decide(name, ctx, images):
            if name == "plan":
                return dict(steps=[dict(kind="follow", goal="黑衣人")])
            return dict(
                action="ambiguous",
                scene="入口",
                match=0,
                instruction="stop",
                evidence="两个候选人",
            )

        with patch("live.decide", side_effect=decide), patch("live.Motor") as m:
            with self.c.lock:
                self.c.command("preview", "a", "跟随黑衣人")
                worker = self.c.worker
            worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertIn("两个候选人", self.c.status)
            m.assert_not_called()

    def test_stop_not_arrival(self):
        def decide(name, ctx, images):
            if name == "plan":
                return dict(steps=[dict(kind="go", goal="会议室")])
            return dict(
                action="navigate",
                scene="入口",
                match=0,
                instruction="Find door",
                evidence="尚未到达",
            )

        with (
            patch("live.decide", side_effect=decide),
            patch.object(self.c.engines, "open") as op,
            patch("live.Motor") as m,
        ):
            op.return_value.step.return_value = dict(
                stop=True, speed=[0, 0, 0], visible=None, ms=100
            )
            with self.c.lock:
                self.c.command("preview", "a", "去会议室")
                worker = self.c.worker
            worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(self.c.snapshot("a")["index"], 0)
            self.assertIn("STOP", self.c.status)
            m.assert_not_called()

    def test_loss_budget(self):
        from live import Run

        self.c.active = True
        r = Run(self.c)
        r.j = Journey([dict(kind="recall", goal="原目标")], 1)
        r.search_phase = "A"
        r.person = {"last": None}
        r.sweeps = 8
        self.assertIn("目击", r.follow({"action": "absent"}, photo))
        r.search_phase = "near"
        self.assertIn("未找到", r.follow({"action": "absent"}, photo))

    def test_vlnce_cold_turns_not_sent(self):
        from live import Run

        self.c.active = self.c.driving = True
        r = Run(self.c)
        nav = MagicMock()
        turn = dict(stop=False, speed=[0.005, 0, 0.945])
        straight = dict(stop=False, speed=[0.458, 0, 0])
        stop = dict(stop=True, speed=[0, 0, 0])
        nav.step.side_effect = [turn, turn, straight, stop]
        with (
            patch.object(self.c.engines, "open", return_value=nav),
            patch.object(r, "wait_authorization"),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "emit") as emit,
        ):
            r.segment("vlnce", "Go")
            emit.assert_called_once()
            self.assertEqual(emit.call_args.args[0], [0.458, 0, 0])
            emit.reset_mock()
            nav.step.side_effect = [turn, stop]
            r.segment("vlnce", "Go")
            emit.assert_not_called()

    def test_cold_preview_once(self):
        from live import Run

        self.c.active = True
        r = Run(self.c)
        op = MagicMock()
        op.step.return_value = dict(stop=True, speed=[0, 0, 0], visible=None, ms=100)
        with (
            patch.object(self.c.engines, "open", return_value=op),
            patch("live.time.monotonic", side_effect=[1, 6, 6, 6, 6, 6, 6, 6, 6, 6]),
            patch.object(r, "check"),
            patch.object(r, "frame", return_value=(6, photo)),
        ):
            with self.assertRaisesRegex(RuntimeError, "STOP"):
                r.segment("vlnce", "Go")
            op.step.assert_called_once()

    def test_complete_route_with_fake_vision(self):
        from live import Run

        c = self.c
        c.active = True
        r = Run(c)
        r.drive = True
        r.j = Journey(
            [
                dict(kind="go", goal="会议室"),
                dict(kind="return", goal="起点"),
                dict(kind="revisit", goal="会议室"),
            ],
            None,
        )
        sequence = iter(
            [
                (0, "navigate"),
                (0, "arrived"),
                (2, "arrived"),
                (2, "navigate"),
                (1, "arrived"),
                (1, "arrived"),
                (1, "navigate"),
                (2, "arrived"),
                (2, "arrived"),
            ]
        )
        positions = []

        def vision(name, context, images):
            if name=="inspect_arrival":
                return dict(proximity="near",evidence="已在会议室门口")
            match, action = next(sequence)
            c.camera.put(time.monotonic(), photo)
            return dict(
                scene="门口",
                target_visible=True,
                match=match,
                action=action,
                instruction="Go",
                evidence="证据",
            )

        def segment(*args):
            positions.append(r.telemetry.current)
            r.sent = True

        with (
            # A continuous fake camera, independent of model initialization time.
            patch.object(c.camera, "latest", side_effect=lambda: (time.monotonic(),photo)),
            patch("live.paired_pose", return_value=Pose(0,0,0)),
            patch.object(r, "ask", side_effect=vision),
            patch.object(r, "segment", side_effect=segment),
        ):
            self.assertIn("通过", r.execute())
        self.assertEqual(positions, [1, 2, 1])
        self.assertEqual(r.telemetry.index, 3)
        self.assertEqual(len(c.db.view(c.site)["nodes"]), 2)

    def test_return_to_explicit_site_node_after_interruption(self):
        from unittest.mock import patch

        from live import Run

        c = self.c
        c.active = True
        first = c.db.save(c.site, "展位", photo)
        plant = c.db.save(c.site, "立柱", photo, first)
        c.text = f"先到大门前，然后重访地点{first}并停下。"
        r = Run(c)

        def decide(name, ctx, images):
            if name == "plan":
                self.assertEqual(ctx["saved_place"], {"id": first, "scene": "展位"})
                return dict(
                    steps=[
                        dict(kind="go", goal="大门"),
                        dict(kind="return", goal="展位"),
                    ]
                )
            if name == "inspect_arrival":
                return dict(proximity="near", evidence="已在门前")
            if ctx["current"]["kind"] == "go":
                return dict(
                    action="arrived",
                    target_visible=True,
                    scene="大门",
                    match=plant,
                    evidence="门前",
                    instruction="Stop",
                )
            self.assertEqual(ctx["destination"], first)
            self.assertEqual(ctx["waypoints"], [first])
            return dict(
                action="help",
                scene="门前",
                match=plant,
                evidence="待确认",
                instruction="Stop",
            )

        with (
            patch("live.decide", side_effect=decide),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
        ):
            self.assertIn("待确认", r.execute())
            self.assertEqual(r.j.current["kind"], "revisit")
        c.text = "重访地点999并停下"
        with (
            patch("live.decide", side_effect=decide),
            patch.object(Run, "observe") as obs,
        ):
            self.assertIn("场地", Run(c).execute())
            obs.assert_not_called()

    def test_numbered_picture_and_return_command(self):
        from live import Run

        c = self.c
        c.active = True
        for i in range(8):
            c.db.save(c.site, f"图{i + 1}", photo)
        c.text = "找到画面3中右侧的出口，走到出口跟前但不出去，然后回到地点2停下，注意避开障碍物"

        def decide(name, ctx, images):
            if name == "plan":
                self.assertEqual([k["id"] for k in ctx["references"]], [3, 2])
                self.assertEqual(len(images), 3)
                return dict(
                    steps=[
                        dict(kind="go", goal="出口前"),
                        dict(kind="return", goal="展位"),
                    ]
                )
            self.assertIn(3, [k["id"] for k in ctx["references"]])
            return dict(
                action="help",
                scene="大厅",
                match=0,
                evidence="待确认",
                instruction="Stop",
            )

        r = Run(c)
        with patch("live.decide", side_effect=decide):
            self.assertIn("待确认", r.execute())
        r.j.index = 1
        self.assertEqual(r.j.destination(), 2)

    def test_observation_timeout_retries_no_motor(self):
        import httpx

        from live import Run

        self.c.active = True
        with (
            patch(
                "live.decide", side_effect=[httpx.ReadTimeout("timeout"), {"ok": True}]
            ),
            patch("live.time.sleep"),
        ):
            r = Run(self.c)
            self.assertTrue(r.ask("observe", {}, [photo])["ok"])
            self.assertEqual(r.telemetry.calls, 2)
            self.assertIsNone(self.c.motor)

    def test_connect_retry_budget_and_cancel(self):
        import httpx

        from live import Run

        c = self.c
        c.active = True
        r = Run(c)
        with (
            patch("live.time.sleep"),
            patch(
                "live.decide",
                side_effect=[
                    httpx.ConnectError("reset"),
                    httpx.ConnectTimeout("connect"),
                    {"ok": True},
                ],
            ),
        ):
            self.assertTrue(r.ask("observe", {}, [photo])["ok"])
            self.assertEqual(r.telemetry.calls, 3)
        with (
            patch("live.time.sleep"),
            patch(
                "live.decide", side_effect=httpx.ConnectError("secret detail")
            ) as api,
        ):
            with self.assertRaisesRegex(RuntimeError, "千问连接") as err:
                r.ask("plan", {}, [photo])
            self.assertNotIn("secret", str(err.exception))
            self.assertEqual(api.call_count, 3)
        with (
            patch("live.time.sleep", side_effect=lambda _: c.finish("已取消")),
            patch("live.decide", side_effect=httpx.ConnectError("reset")) as api,
        ):
            with self.assertRaises(InterruptedError):
                r.ask("plan", {}, [photo])
            api.assert_called_once()

    def test_long_evidence_is_not_a_motion_field(self):
        import json

        data = dict(
            scene="黑色地毯",
            action="navigate",
            match=0,
            evidence="地面纹理。" * 80,
            instruction="Walk straight ahead and stop.",
        )

        def reply(*args):
            return {
                "output": [
                    dict(
                        type="function_call", name="observe", arguments=json.dumps(data)
                    )
                ]
            }

        with patch("adapters.request_model", side_effect=reply) as api:
            self.assertEqual(decide("observe", {}, [photo]), data)
            api.assert_called_once()
            data["instruction"] = ""
            from jsonschema import ValidationError

            with self.assertRaises(ValidationError):
                decide("observe", {}, [photo])

    def test_long_instruction_reaches_lightnav_intact_without_retry(self):
        import json

        from live import Run

        self.c.active = True
        r = Run(self.c)

        def reply(instruction):
            args = dict(
                scene="门",
                match=0,
                action="navigate",
                evidence="门在右侧",
                instruction=instruction,
            )
            return dict(
                output=[
                    dict(
                        type="function_call", name="observe", arguments=json.dumps(args)
                    )
                ]
            )

        instruction = (
            "Follow the dark carpet along the center of the exhibition hall toward the "
            "pillar with the green plant, keeping the row of white chairs on the left "
            "and the bright tiled corridor on your right. Approach the open white fire "
            "door and stop before the threshold without crossing it."
        )
        self.assertGreater(len(instruction), 220)
        with patch("adapters.request_model", return_value=reply(instruction)) as api:
            result = r.ask("observe", {}, [photo])
            api.assert_called_once()
            payload = api.call_args.args[0]
            field = payload["tools"][0]["parameters"]["properties"]["instruction"]
            self.assertNotIn("maxLength", field)
            self.assertNotIn("220", payload["input"][0]["content"][0]["text"])
            self.assertEqual(result["instruction"], instruction)
        nav = streams.Navigator.__new__(streams.Navigator)
        nav.seq = 0
        with patch.object(nav, "call", return_value=dict(seq=0, stop=True)) as send:
            nav.step(photo, result["instruction"])
            self.assertEqual(send.call_args.kwargs["instruction"], instruction)

    def test_bad_observation_correction(self):
        import json

        from live import Run

        c = self.c
        c.active = True
        r = Run(c)

        def reply(match):
            data = dict(
                scene="地毯",
                action="navigate",
                match=match,
                evidence="直行",
                instruction="Walk straight ahead.",
            )
            return dict(
                output=[
                    dict(
                        type="function_call", name="observe", arguments=json.dumps(data)
                    )
                ]
            )

        with patch(
            "adapters.request_model", side_effect=[reply("bad"), reply(0)]
        ) as api:
            self.assertEqual(r.ask("observe", {}, [photo])["match"], 0)
            self.assertIn(
                "match", api.call_args.args[0]["input"][0]["content"][0]["text"]
            )
            self.assertTrue(any("match" in m for m in c.log))
        with patch("adapters.request_model", return_value=reply("bad")):
            with self.assertRaisesRegex(RuntimeError, "格式"):
                r.ask("observe", {}, [photo])
        self.assertIsNone(c.motor)

    def test_short_forward_request_never_repeats_after_motion(self):
        from live import Run

        c = self.c
        c.active = c.driving = True
        c.text = "沿着前方黑色地毯缓慢直行一小段，然后停下来。"
        r = Run(c)

        def segment(task, instruction):
            r.sent = True

        with (
            patch(
                "live.decide",
                side_effect=[
                    dict(steps=[dict(kind="go", goal="黑色地毯直行")]),
                    dict(
                        action="navigate",
                        scene="地毯",
                        instruction="Move forward",
                        match=0,
                        evidence="地毯",
                    ),
                ],
            ),
            patch.object(r, "segment", side_effect=segment) as seg,
        ):
            self.assertIn("单段", r.execute())
            seg.assert_called_once()

    def test_straight_task_preserves_lightnav_turns_until_stop(self):
        from live import Run

        self.c.active = self.c.driving = True
        self.c.text = "沿黑色地毯直行一小段然后停下来"
        r = Run(self.c)
        r.j = Journey([dict(kind="go", goal="沿地毯向前")], None)
        turn = dict(stop=False, speed=[0.01, 0, 0.945])
        nav = MagicMock()
        commands = [
            [0.4529, 0, 0.0004],
            [0.4394, 0.0596, 0.4399],
            turn["speed"],
            [-0.02, 0.3, -0.72],
        ]
        nav.step.side_effect = (
            [turn, turn]
            + [dict(stop=False, speed=s) for s in commands]
            + [dict(stop=True, speed=[0, 0, 0])]
        )
        with (
            patch.object(self.c.engines, "open", return_value=nav),
            patch.object(r, "wait_authorization"),
            patch.object(r, "frame", side_effect=lambda: (time.monotonic(), photo)),
            patch.object(r, "emit") as emit,
        ):
            emit.side_effect = lambda *_, path=None: setattr(r, "sent", True)
            r.segment("vlnce", "Go")
            self.assertEqual([c.args[0] for c in emit.call_args_list], commands)
            self.assertEqual(r.stops, 1)

    @patch("live.link_up", new=lambda: True)
    def test_manual_pause_and_explicit_continue_does_not_replay(self):
        from live import Run

        c = self.c
        c.active = c.driving = c.authorized = c.enabled = True
        c.text = "先到大门前，然后重访地点2并停下"
        r = c.worker = Run(c)
        r.j = Journey(
            [dict(kind="go", goal="大门"), dict(kind="revisit", goal="展位")], 4
        )
        r.j.index = 1
        r.j.saved["展位"] = 2
        r.here = 6
        r.sent = True
        c.command("pause", "a")
        self.assertTrue(c.paused)
        self.assertFalse(c.authorized)
        with (
            patch("live.Run.start"),
            patch.object(c.feedback, "begin_drive"),
            patch("live.Motor") as motor,
        ):
            c.command("drive", "a", "继续完成上次任务")
            self.assertFalse(c.authorized or c.run_ready)
            self.assertEqual(c.worker.j.destination(), 2)
            self.assertEqual(c.worker.here, 6)
            self.assertTrue(c.worker.sent)
            self.assertIsNone(c.worker.reference)
            motor.assert_not_called()

    def test_heartbeat(self):
        c = self.c
        c.active = c.driving = True
        c.owner = "t"
        c.run_ready = True
        c.last_seen = time.monotonic()
        c.command(
            "authorize",
            "t",
            version=c.version,
            pulse=1,
            sent_ms=int(time.time() * 1000),
        )
        self.assertTrue(c.authorized)
        c.last_beat -= 1
        with patch.object(c.feedback, "guard"):
            c.tick()
        self.assertFalse(c.driving)
        self.assertFalse(c.authorized)
        c.command("stop", "t", version=c.version)
        c.command("authorize", "t", version=c.version, pulse=2)
        self.assertFalse(c.authorized)

    def test_preview_result_visible(self):
        from live import Run

        c = self.c
        c.active = True
        c.worker = r = Run(c)
        for resource in (r.tree, r.tools, r.route_vision, r.prefetch):
            self.addCleanup(resource.close)
        r.telemetry.pred = {"ms": 200}
        c.finish("只读预览完成")
        self.assertEqual(c.snapshot("t")["pred"], {"ms": 200})

    def test_disappearing_target_requires_new_identity_check(self):
        t = TargetCheck()
        t.accept(True, False, 0)
        t.accept(True, False, 0.1)
        t.accept(False, False, 0.2)
        self.assertFalse(t.accept(True, False, 0.3))
        self.assertFalse(t.accept(True, False, 0.4))

    def test_obsolete_authorize(self):
        c = self.c
        c.active = c.driving = True
        c.owner = "a"
        c.command("authorize", "a", version=c.version, pulse=1, sent_ms=1)
        self.assertFalse(c.authorized)

    def test_fresh_view_required_for_drive(self):
        from live import Run

        self.c.active = self.c.driving = True
        r = Run(self.c)
        r.reference = photo
        with (
            patch.object(self.c.engines, "open") as nav,
            patch.object(r, "wait_authorization"),
            patch("live.different", return_value=True),
        ):
            r.segment("vlnce", "go")
            nav.return_value.step.assert_not_called()
