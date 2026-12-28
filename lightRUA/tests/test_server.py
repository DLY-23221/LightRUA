import json
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import adapters
from server import create_app


class Prewarm(unittest.TestCase):
    def test_prewarm_only_opens_navigation(self):
        from live import Live

        app = create_app(":memory:", enable_drive=True, prewarm=True)
        ready = threading.Event()
        note = Live.note

        def report(live, message):
            note(live, message)
            if message == "LightNav 预热完成":
                ready.set()

        with (
            patch("streams.Engines.open") as engine,
            patch("streams.Camera.start") as connect,
            patch.object(Live, "note", report),
            TestClient(app),
        ):
            self.assertTrue(ready.wait(2))
            self.assertEqual(engine.call_args.args[0], "vlnce")
            engine.return_value.close.assert_called_once()
            connect.assert_not_called()
            live = app.state.live
            self.assertIsNone(live.motor)
            self.assertFalse(live.authorized or live.active)


class Shell(unittest.TestCase):
    def setUp(self):
        self.app = create_app(":memory:")
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8060")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.headers = {
            "origin": "http://127.0.0.1:8060",
            "X-Tab": "a" * 32,
            "X-Console": self.app.state.token,
        }

    def test_brake_photos_never_change_the_prediction_sequence(self):
        live = self.app.state.live
        run = "d" * 32
        with live.lock:
            live.db.append_events(live.site, run, [
                dict(kind="front_frame", stamp=10., available=True, step=0),
                dict(kind="prediction", stamp=11., step=0),
                dict(kind="front_frame", stamp=12., available=False, step=0),
            ], images=[(live.site,run,10.,b"brake"), (live.site,run,11.,b"model")])
        base = f"/api/observation/{run}/"
        def read(suffix):
            return self.client.get(base + suffix, headers=self.headers)
        self.assertEqual(read("1").content, b"model")
        self.assertEqual(read("1?source=front_frame").content, b"brake")
        self.assertEqual(read("2?source=front_frame").status_code, 404)
        self.assertEqual(read("1?source=arbitrary").status_code, 422)

    def test_monitoring_skips_memory_and_heartbeat_skips_full_projection(self):
        live = self.app.state.live
        headers = {**self.headers, "X-Live-View": "monitor"}
        full = self.client.get("/api/live", headers=self.headers).json()
        self.assertIn("long_memory", full)
        with patch.object(live.db.store, "summary", return_value={}) as load:
            compact = self.client.get("/api/live", headers=headers).json()
            load.assert_not_called()
            self.assertFalse(compact.keys() & {"graph", "long_memory", "passages"})
            for key in ["site", "authorized", "version", "active", "status"]:
                self.assertEqual(compact[key], full[key])
        with patch.object(live, "snapshot", return_value={}) as render:
            result = self.client.post(
                "/api/live", headers=headers,
                json={"action": "heartbeat", "version": "stale", "pulse": 1},
            )
            render.assert_not_called()
            self.assertEqual(result.json(), {"version": live.version, "authorized": False})

    def test_map_build_requires_idle_and_download_is_site_scoped(self):
        live = self.app.state.live
        run = "d" * 32
        with live.lock:
            live.owner = "b" * 32
            live.db.db.execute(
                "insert into sfm_maps values(?,?,?,?,?,?)",
                ("other", run, "{}", b"x", b"ply", "[]"),
            )
        result = self.client.post(
            "/api/map-build", headers=self.headers, json={"run": run}
        )
        self.assertEqual(result.status_code, 409)
        self.assertEqual(
            self.client.get(
                "/api/map-ply?run=" + run, headers=self.headers
            ).status_code,
            404,
        )

    def test_route_api_is_scoped(self):
        from trail import Pose, Trail

        live = self.app.state.live
        with live.lock:
            old = Trail()
            old.capture(
                live.db, live.site, Pose(0, 0, 0), adapters.sample(), "start", 1
            )
            Trail().capture(
                live.db, live.site, Pose(3, 0, 0), adapters.sample(), "start", 3
            )

        def get(url):
            return self.client.get("/api/" + url, headers=self.headers)

        key = get("live").json()["route_key"]
        self.assertEqual(get("route").json()[0]["id"], key)
        self.assertEqual(get("routes").json()[1]["run"], old.id)
        history = get(f"spatial?run={old.id}").json()
        self.assertEqual(history["track"], [[0, 0]])
        self.assertIsNone(history["robot"])
        self.assertEqual(get("spatial").json()["track"], [[3, 0]])
        self.assertEqual(get("route?run=" + old.id).json()[0]["node"], 1)
        self.assertEqual(get(f"keyframe/{key}").headers["content-type"], "image/jpeg")
        self.assertEqual(self.client.get(f"/api/keyframe/{key}").status_code, 403)
        with live.lock:
            live.command("site", "a" * 32, site="其他")
        self.assertEqual(get(f"keyframe/{key}").status_code, 404)
        self.assertEqual(get("route").json(), [])
        self.assertFalse(get(f"spatial?run={old.id}").json()["track"])
        self.assertEqual(get("routes").json(), [])
        self.assertEqual(get("route?run=" + old.id).json(), [])

    def test_field_history_is_site_scoped(self):
        live = self.app.state.live
        key = "c" * 32
        events = [dict(kind="start", text="返回"), dict(kind="finish", message="结束")]
        with live.lock:
            live.db.append_events(live.site, key, events)

        def read(url):
            return self.client.get("/api/field-runs" + url, headers=self.headers)

        self.assertEqual(read("").status_code, 200)
        self.assertEqual(read("").json()[0]["run"], key)
        self.assertEqual(read("/" + key).json(), events)
        with live.lock:
            live.command("site", "a" * 32, site="隔壁")
        self.assertEqual(read("").json(), [])
        self.assertEqual(read("/" + key).status_code, 404)

    def test_offline_review_checks_site_and_motion_before_start_and_commit(self):
        from trail import Pose, Trail

        live = self.app.state.live
        track = Trail()
        with live.lock:
            for n in range(3):
                track.capture(live.db, live.site, Pose(n, 0, 0), adapters.sample())

        def submit():
            return self.client.post(
                "/api/route-review",
                headers=self.headers,
                json={"run": track.id, "through": 2},
            )

        data = dict(ids=[1, 2, 3], through=2, frames={})
        with patch("server.review", return_value=data, create=True) as run:
            live.active = True
            self.assertEqual(submit().status_code, 409)
            live.active = False
            run.assert_not_called()
            self.assertEqual(submit().json(), data)
            self.assertEqual(live.db.route(live.site)[0]["review"], data)

            def switch(*args):
                live.site = "新场地"
                return data

            run.side_effect = switch
            self.assertEqual(submit().status_code, 409)
            self.assertEqual(submit().status_code, 404)
            self.assertEqual(run.call_count, 2)

    def test_origin(self):
        for bad in ({"origin": "http://example.org"}, {"X-Console": "no"}):
            response = self.client.post("/api/probe/qwen", headers=self.headers | bad)
            self.assertEqual(response.status_code, 403)

    def test_lease(self):
        state = self.client.get("/api/state", headers=self.headers).json()
        data = dict(action="start", text="去讲台", version=state["version"])
        response = self.client.post("/api/command", json=data, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        data["version"] = response.json()["version"]
        other = self.headers | {"X-Tab": "b" * 32}
        self.assertEqual(
            self.client.post("/api/command", json=data, headers=other).status_code, 409
        )
        self.app.state.control.last_seen -= 30
        self.assertEqual(
            self.client.get("/api/state", headers=other).json()["status"], "paused"
        )

    def test_disconnected(self):
        with patch(
            "adapters.connect", side_effect=ConnectionRefusedError("private-token")
        ):
            response = self.client.post("/api/probe/lightnav", headers=self.headers)
            self.assertFalse(response.json()["ok"])
            self.assertNotIn("private-token", response.text)

    def test_model_tool(self):
        with patch(
            "adapters.request_model",
            return_value={
                "output": [
                    {
                        "type": "function_call",
                        "name": "record_scene",
                        "arguments": json.dumps(
                            {"scene": "走廊", "landmarks": ["一扇门"]}
                        ),
                    }
                ]
            },
        ) as req:
            self.assertIn("走廊", adapters.inspect_image(b"image")["scene"])
            self.assertTrue(req.called)
        with patch(
            "adapters.request_model",
            return_value={
                "output": [{"type": "function_call", "name": "move", "arguments": "{}"}]
            },
        ):
            with self.assertRaises(ValueError):
                adapters.inspect_image(b"image")

    def test_lightnav_sample(self):
        with patch("adapters.connect") as connect:
            socket = connect.return_value.__enter__.return_value

            def reply(action, **data):
                return json.dumps({"action": action, "data": {"rc": 0, **data}})

            socket.recv.side_effect = [
                reply("login", task="vlnce", horizon=10),
                reply("reset"),
                reply("next", seq=0, visible=None, stop=True, latency_ms=120.5),
            ]
            result = adapters.check_lightnav(b"jpeg")
            self.assertTrue(result["stop"])
            self.assertEqual(
                [json.loads(c.args[0])["action"] for c in socket.send.call_args_list],
                ["login", "reset", "next"],
            )

    def test_expired_owner(self):
        c = self.app.state.control
        c.owner = "old"
        c.last_seen = c.m.clock()
        c.m.status = "done"
        self.assertFalse(c.state("new")["readonly"])

    def test_image_changed(self):
        with (
            patch("adapters.request_model") as req,
            patch("adapters.sample", return_value=b"changed"),
        ):
            r = self.client.post(
                "/api/probe/qwen", headers=self.headers, json={"digest": "a" * 64}
            )
            req.assert_not_called()
            self.assertEqual(r.status_code, 409)

    def test_preview_matches_upload(self):
        with (
            patch("adapters.sample", return_value=b"jpeg"),
            patch("adapters.inspect_image", return_value={}) as describe,
        ):
            digest = self.client.get("/api/photo", headers=self.headers).headers[
                "x-photo-digest"
            ]
            r = self.client.post(
                "/api/probe/qwen", headers=self.headers, json={"digest": digest}
            )
            describe.assert_called_once_with(b"jpeg")
            self.assertTrue(r.json()["ok"])

    def test_live_disabled(self):
        s = self.client.get("/api/live", headers=self.headers)
        self.assertEqual(s.status_code, 200)
        self.assertFalse(s.json()["enabled"])
        self.assertEqual(
            self.client.get("/api/frame", headers=self.headers).status_code, 409
        )
        r = self.client.post(
            "/api/live",
            headers=self.headers,
            json=dict(action="drive", text="去门口", version=s.json()["version"]),
        )
        self.assertEqual(r.status_code, 409)

    def test_site(self):
        s = self.client.get("/api/live", headers=self.headers).json()
        r = self.client.post(
            "/api/live",
            headers=self.headers,
            json=dict(action="site", site="临时实验室", version=s["version"]),
        )
        self.assertEqual(r.json()["site"], "临时实验室")
        r = self.client.post(
            "/api/live",
            headers=self.headers,
            json=dict(action="clear", site="临时实验室", version=s["version"]),
        )
        self.assertEqual(r.status_code, 409)

    def test_odom_web(self):
        s = self.client.get("/api/live", headers=self.headers).json()
        self.assertFalse(s["odom"]["fresh"])
        r = self.client.post(
            "/api/live",
            headers=self.headers,
            json=dict(action="record", version=s["version"]),
        )
        self.assertEqual(r.status_code, 409)
        self.assertIn("遥控记录", self.client.get("/").text)
