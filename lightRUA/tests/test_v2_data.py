import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import adapters
from dataset import export
from live import Live, Run
from server import create_app


class Capture(unittest.TestCase):
    def test_late_cloud_request_correlates_to_cancel_without_leaking_late_reply(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = True
        r = c.worker = Run(c)
        started = threading.Event()
        release = threading.Event()

        def hold(*args):
            started.set()
            release.wait(2)
            return dict(action="continue", message="late")

        with patch("live.decide", side_effect=hold):

            def run():
                try:
                    r.ask_once("review", {}, [])
                except InterruptedError:
                    pass

            t = threading.Thread(target=run)
            t.start()
            self.assertTrue(started.wait(1))
            c.finish("stop")
            release.set()
            t.join()
        events = c.db.events(c.site, r.trail.id)
        self.assertEqual(
            [e["kind"] for e in events],
            ["start", "cloud_start", "cloud_cancel", "finish"],
        )
        self.assertEqual(events[1]["call_id"], events[2]["call_id"])
        self.assertNotIn("late", repr(events))

    def test_review_roundtrip_scoped_and_outcome_is_not_inferred(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app = create_app(root / "missions.db")
            with TestClient(app, base_url="http://127.0.0.1:8060") as api:
                live = app.state.live
                headers = {
                    "origin": "http://127.0.0.1:8060",
                    "X-Tab": "a" * 32,
                    "X-Console": app.state.token,
                }
                rid = "b" * 32
                with live.lock:
                    live.db.append_events(
                        live.site,
                        rid,
                        [
                            dict(kind="start"),
                            dict(
                                kind="prediction",
                                stamp=1,
                                step=0,
                                prediction={"stop": False},
                            ),
                            dict(kind="finish", message="stop"),
                        ],
                    )
                data = dict(
                    run=rid,
                    task="return_multi",
                    setting="same",
                    outcome="aborted",
                    collision=True,
                    interventions=1,
                    note="墙角",
                    corrections=[dict(index=1, action="stop")],
                )

                def post(**change):
                    return api.post(
                        "/api/assess", headers=headers, json=dict(data, **change)
                    )

                self.assertEqual(post().status_code, 200)
                self.assertEqual(
                    post(corrections=[dict(index=99, action="left")]).status_code, 409
                )
                report = export(root, rid)
                self.assertEqual(report["interventions"], 1)
                self.assertEqual(report["outcome"], "aborted")
                self.assertTrue(report["collision"])
                self.assertEqual(report["corrections"], [dict(index=1, action="stop")])
                self.assertEqual(
                    api.get("/api/assess/" + rid, headers=headers).json()["note"],
                    "墙角",
                )
                with live.lock:
                    live.site = "different"
                self.assertEqual(post().status_code, 409)
                self.assertEqual(
                    api.get("/api/assess/" + rid, headers=headers).status_code, 404
                )
                with live.lock:
                    live.db.clear("默认场地")
                self.assertEqual(
                    live.db.db.execute("select count(*) from assessments").fetchone()[
                        0
                    ],
                    0,
                )

    def test_prediction_photo_join_and_site_clear(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = Live(root / "places.db")
            self.addCleanup(c.close)
            c.active = c.driving = c.authorized = True
            r = c.worker = Run(c)
            r.sample_image(10.0, adapters.sample(), "vlnce")
            r.sample_image(12.0, adapters.sample(), "tracking")
            r.record("prediction", stamp=10, prediction=dict(stop=True))
            c.finish("stop")
            report = export(root, r.trail.id, root / "out")
            self.assertEqual(report["images"], 1)
            self.assertTrue((root / "out" / "observation-1.jpg").is_file())
            c.db.clear(c.site)
            self.assertEqual(
                c.db.db.execute("select count(*) from run_rgb").fetchone()[0], 0
            )
