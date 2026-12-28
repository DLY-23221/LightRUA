"""Exercise survey persistence without hardware, production data or network."""

import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from import_site_scan import install
from server import create_app
from site_scan import SITE, corrections, overlay
from trail import Pose


class ScanTests(unittest.TestCase):
    def test_pose_and_cost_follow_the_same_transform(self):
        rows = [
            (1, 0, 0, [2, 4, math.pi / 2, 21]),
            (2, 0, 0, None),
            (3, 0, 0, [2, 6, math.pi / 2, 24]),
        ]
        raw = {
            "robot": [2, 0, 0],
            "nodes": [{"xy": [1, 0]}],
            "targets": [{"ray": [2, 0, 0], "xy": [3, 0]}],
            "track": [],
            "paths": [{"points": [[1, 0], [3, 0]]}],
            "plan": [[3, 0]],
            "costmap": {"bounds": [[0, -1], [2, 1]]},
        }
        data = overlay(raw, rows, {})
        self.assertEqual(data["scan"]["anchors"], 2)
        self.assertAlmostEqual(data["robot"][1], 5)
        self.assertAlmostEqual(data["track"][1][0], 2)
        self.assertAlmostEqual(data["targets"][0]["ray"][2], math.pi / 2)
        self.assertEqual(data["targets"][0]["xy"], data["plan"][0])
        self.assertEqual(
            data["paths"][0]["points"], [data["nodes"][0]["xy"], data["plan"][0]]
        )
        self.assertAlmostEqual(data["costmap"]["yaw"], math.pi / 2)
        for actual, expected in zip(
            data["costmap"]["bounds"], [[1.0, 3.0], [3.0, 5.0]], strict=True
        ):
            self.assertLess(math.dist(actual, expected), 1e-9)
        self.assertEqual(raw["robot"], [2, 0, 0])
        self.assertNotIn("yaw", raw["costmap"])
        self.assertIsNone(overlay(raw, [(0, 0, 0, None)], {})["robot"])
        rows[1] = (2, 0, 0, [100, 100, 0, 100])
        self.assertEqual(corrections(rows)[1], 2)

    def test_site_scope_reopen_and_clear(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("site_scan.ScanLocator") as locator,
        ):
            base = Path(tmp) / "site-scan"
            base.mkdir()
            (base / "manifest.json").write_text(
                json.dumps(
                    {
                        "site": SITE,
                        "revision": "abc",
                        "bounds": [0, 0, 10, 10],
                        "count": 30,
                    }
                )
            )
            (base / "plan.png").write_bytes(b"plan")
            (base / "room.ply").write_bytes(b"cloud")
            with self.assertRaises(FileExistsError):
                install(Path(tmp), base)
            locator.return_value.fix.side_effect = [
                ([1, 2, 0, 22], 1),
                ([2, 2, 0, 25], 2),
            ]
            locator.return_value.observe.return_value = [[1, 2, 0, 12, 34, 56]]

            def client():
                app = create_app(Path(tmp) / "missions.db")
                return TestClient(
                    app,
                    base_url="http://127.0.0.1:8060",
                    headers={"X-Tab": "f" * 32, "X-Console": app.state.token},
                )

            path = "/api/site-scan/"
            with client() as api:
                c = api.app.state.live
                self.assertEqual(api.get("/api/spatial").json()["scan"]["count"], 30)
                self.assertEqual(api.get(path + "room?rev=abc").content, b"cloud")
                self.assertEqual(api.get(path + "plan?rev=abc").content, b"plan")
                self.assertEqual(api.get(path + "plan?rev=xyz").status_code, 404)
                with c.lock:
                    for x in [0, 1]:
                        c.db.add_frame(
                            SITE, "run", Pose(x, 0, 0), "start", None, b"test"
                        )
                deadline = time.monotonic() + 3
                while (
                    c.spatial_view()["scan"]["pending"] and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                self.assertEqual(c.spatial_view()["track"], [[1, 2], [2, 2]])
                new_points = api.get(path + "observations?rev=abc").json()["points"]
                self.assertEqual(new_points, [[1, 2, 0, 12, 34, 56]])
            with client() as api:
                c = api.app.state.live
                self.assertEqual(c.scan.samples(), new_points)
                self.assertEqual(c.spatial_view()["track"], [[1, 2], [2, 2]])
                c.site = "另一处"
                self.assertNotIn("scan", c.spatial_view())
                for layer in ("room", "plan", "observations"):
                    self.assertEqual(
                        api.get(path + layer + "?rev=abc").status_code, 404
                    )
                c.site = SITE
                with c.lock:
                    c.db.clear(SITE)
                self.assertFalse(c.scan.samples())
                self.assertFalse(c.spatial_view()["track"])
                self.assertEqual(api.get(path + "room?rev=abc").content, b"cloud")
            self.assertEqual(locator.return_value.fix.call_count, 2)
