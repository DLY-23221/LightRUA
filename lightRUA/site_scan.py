"""Permanent local scan and append-only visual observations for the console.

Only consistent raw anchors may place the independent survey prior on a costmap.
"""

import json
import logging
import math
import os
import threading
from collections import deque
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from atlas import Transform

SITE = "默认场地"
log = logging.getLogger(__name__)


class ScanLocator:
    def __init__(self, path):
        import pycolmap as colmap

        with np.load(path, allow_pickle=False) as data:
            self.xyz = data["xyz"]
            params = data["camera"].copy()
            params[:3] *= 384 / 960
            self.camera = colmap.Camera(
                model="RADIAL", width=384, height=216, params=params
            )
            self.flann = cv2.FlannBasedMatcher(
                {"algorithm": 1, "trees": 5}, {"checks": 90}
            )
            self.flann.add([data["desc"].astype("f")])
            self.flann.train()

    def fix(self, jpeg):
        from relocalize import query_features

        # Keep the calibrated 384px camera coordinates even for the second
        # octave. Multiple descriptors for one pixel cannot vote twice.
        xy, desc = query_features(jpeg)
        matches = self.flann.knnMatch(desc, k=2) if len(desc) else ()
        base = self.solve(xy, desc, matches, 0.87)
        if base and base[0][3] >= 20:
            return base
        fine, features = query_features(jpeg, width=576)
        if not len(features):
            return base
        pairs = list(matches)
        offset = len(desc)
        for a, b in self.flann.knnMatch(features, k=2):
            a.queryIdx += offset
            pairs.append((a, b))
        refined = self.solve(
            np.concatenate([xy, fine]),
            np.concatenate([desc, features]),
            pairs,
            0.79,
            unique=True,
        )
        if not refined:
            return base
        if base and (
            base[0][3] >= refined[0][3]
            or not agree((0, 0, 0, base[0]), (0, 0, 0, refined[0]))
        ):
            return base
        return refined

    def solve(self, xy, desc, pairs, ratio, *, unique=False):
        import pycolmap as colmap

        matches = {}
        seen = set()
        for a, b in sorted(pairs, key=lambda pair: pair[0].distance):
            if a.distance >= ratio * b.distance or a.trainIdx in matches:
                continue
            if unique:
                cell = tuple((xy[a.queryIdx] / 3).astype(int))
                if cell in seen:
                    continue
                seen.add(cell)
            matches[a.trainIdx] = a.queryIdx
        if len(matches) < 12:
            return
        x = xy[list(matches.values())]
        y = self.xyz[list(matches)]
        options = colmap.AbsolutePoseEstimationOptions()
        options.ransac.random_seed = 0
        options.ransac.max_error = 2.4
        options.ransac.max_num_trials = 1000
        result = colmap.estimate_and_refine_absolute_pose(x, y, self.camera, options)
        if not result or result["num_inliers"] < max(12, len(x) * 0.24):
            return
        if min(np.ptp(x[result["inlier_mask"]], axis=0)) < 40:
            return
        pose = result["cam_from_world"].inverse()
        pos = pose.translation
        rotation = pose.rotation.matrix()
        axis = rotation[:, 2]
        if (
            not np.isfinite(pos).all()
            or abs(pos[2]) > 0.19
            or abs(axis[2] + 0.15) > 0.15
        ):
            return
        # Calibrated scanner mounting offset from chassis centre, metres and radians.
        yaw = math.atan2(axis[1], axis[0]) - 0.03
        body = Transform(*pos[:2], yaw).point(-0.36, 0.06)
        return [*body, yaw, result["num_inliers"]], (xy, desc, pos, rotation)

    def observe(self, before, now, jpeg):
        """Triangulate only parallax-supported new RGB samples in survey coordinates."""
        a, da, pa, ra = before
        b, db, pb, rb = now
        if not 0.25 < np.linalg.norm(pa - pb) < 2.0:
            return []
        pairs = [
            (m.queryIdx, m.trainIdx)
            for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
            if m.distance < 0.70 * n.distance
        ]
        if len(pairs) < 8:
            return []
        i, j = np.array(pairs).T
        src, dst = a[i], b[j]

        def rays(xy, rot):
            v = np.c_[self.camera.cam_from_img(xy), np.ones(len(xy))] @ rot.T
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        u, v = rays(src, ra), rays(dst, rb)
        dot = (u * v).sum(1)
        offset = pb - pa
        s = (u @ offset - dot * (v @ offset)) / np.maximum(1 - dot * dot, 1e-9)
        t = dot * s - v @ offset
        first = pa + u * s[:, None]
        second = pb + v * t[:, None]
        mid = (first + second) / 2
        good = (
            (dot < 0.998)
            & (s > 0.45)
            & (t > 0.45)
            & (s < 9)
            & (t < 9)
            & (np.linalg.norm(first - second, axis=1) < 0.035)
            & (mid[:, 2] > -0.55)
            & (mid[:, 2] < 2.15)
        )
        if good.sum() < 6:
            return []
        rgb = cv2.resize(cv2.imdecode(np.frombuffer(jpeg, "u1"), 1), (384, 216))[
            :, :, ::-1
        ]
        x, y = dst[good].astype(int).T
        return np.c_[mid[good].round(3), rgb[y.clip(0, 215), x.clip(0, 383)]].tolist()


def anchor(row):
    x, y, yaw, hit = row
    angle = math.remainder(hit[2] - yaw, math.tau)
    a, b = Transform(yaw=angle).point(x, y)
    return Transform(hit[0] - a, hit[1] - b, angle)


def agree(a, b):
    t = anchor(a)
    return (
        math.dist(t.point(*b[:2]), b[3][:2]) < 0.55
        and abs(math.remainder(t.yaw - anchor(b).yaw, math.tau)) < 0.15
    )


def corrections(rows):
    good = [i for i, r in enumerate(rows) if r[3]]
    trusted = [
        i
        for i in good
        if any(
            i != j and abs(i - j) <= 6 and agree(rows[i], rows[j])
            for j in range(max(i - 6, 0), min(i + 7, len(rows)))
            if rows[j][3]
        )
    ]
    # A single high-support fix can show an initial pose before the second keyframe.
    if not trusted and good and rows[good[0]][3][3] >= 20 and len(rows) <= 3:
        trusted = [good[0]]
    if not trusted:
        return [], 0
    # Interpolate *corrections* across gaps. Keep the odometric shape of each segment.
    angles = np.unwrap([anchor(rows[i]).yaw for i in trusted])
    delta = np.array(
        [[r[3][0] - r[0], r[3][1] - r[1]] for r in (rows[i] for i in trusted)]
    )
    positions = np.arange(len(rows))
    fields = [np.interp(positions, trusted, v) for v in (*delta.T, angles)]
    out = []
    for i, (dx, dy, angle) in enumerate(zip(*fields)):
        x, y = rows[i][:2]
        if i < trusted[0] or i > trusted[-1]:
            out.append(anchor(rows[trusted[0] if i < trusted[0] else trusted[-1]]))
        else:
            a, b = Transform(yaw=angle).point(x, y)
            out.append(Transform(x + dx - a, y + dy - b, angle))
    return out, len(trusted)


def overlay(data, rows, info):
    transforms, count = corrections(rows)
    result = dict(data, scan=dict(info, anchors=count))
    if not transforms:
        return dict(
            result,
            robot=None,
            track=[],
            nodes=[],
            paths=[],
            targets=[],
            plan=[],
            costmap=None,
            plan_kind="",
            itinerary=[],
            aligned=0,
        )

    def near(point):
        return transforms[
            min(range(len(rows)), key=lambda i: math.dist(point, rows[i][:2]))
        ]

    def move(point):
        return near(point).point(*point)

    live = transforms[-1]
    result["track"] = [t.point(*row[:2]) for t, row in zip(transforms, rows)]
    result["nodes"] = [dict(n, xy=move(n["xy"])) for n in data["nodes"]]
    result["paths"] = [
        dict(p, points=[move(x) for x in p["points"]]) for p in data["paths"]
    ]
    result["targets"] = []
    for target in data["targets"]:
        t = near(target["ray"][:2])
        result["targets"].append(
            dict(
                target,
                ray=t.ray(*target["ray"]),
                xy=t.point(*target["xy"]) if target["xy"] else None,
            )
        )
    result["plan"] = [live.point(*p) for p in data["plan"]]
    if data["robot"]:
        result["robot"] = live.ray(*data["robot"])
    if data["costmap"]:
        cost = data["costmap"]
        (x, y), (u, v) = cost["bounds"]
        a, b = live.point((x + u) / 2, (y + v) / 2)
        w, h = (u - x) / 2, (v - y) / 2
        result["costmap"] = dict(
            cost, bounds=[[a - w, b - h], [a + w, b + h]], yaw=live.yaw
        )
    return result


class SiteScan:
    """One background worker per installed scan. Writes only derived display data."""

    @classmethod
    def open(cls, controller, path):
        if path == ":memory:":
            return
        root = Path(path).parent / "site-scan"
        if not (root / "manifest.json").is_file():
            return
        return cls(controller, root)

    def __init__(self, c, root):
        self.root = root
        self.c = c
        self.info = json.loads((root / "manifest.json").read_text())
        if self.info["site"] != SITE:
            raise ValueError("底图场地不匹配")
        self.rev = self.info["revision"]
        self.version = 0
        self.layer = None
        self.layer_state = "loading"
        self.latest = {}
        self.pending = deque()
        self.originals = {}
        self.ready = threading.Event()
        self.closed = False
        self.voxels = {}
        self.changes = 0
        db = c.db.db
        db.executescript("""
        CREATE TABLE IF NOT EXISTS scan_observations(
          rev TEXT, frame INTEGER, fix TEXT, samples TEXT, PRIMARY KEY(rev,frame));
        CREATE TRIGGER IF NOT EXISTS clear_scan_observation AFTER DELETE ON route_frames
          BEGIN DELETE FROM scan_observations WHERE frame=OLD.id; END;
        CREATE TABLE IF NOT EXISTS scan_epoch(rev TEXT PRIMARY KEY, first_id INTEGER);
        """)
        with db:
            db.execute(
                "INSERT OR IGNORE INTO scan_epoch SELECT ?,coalesce(max(id),0)+1 FROM route_frames",
                (self.rev,),
            )
        self.first = db.execute(
            "SELECT first_id FROM scan_epoch WHERE rev=?", (self.rev,)
        ).fetchone()[0]
        for frame, raw in db.execute(
            """SELECT frame,samples FROM scan_observations s
                JOIN route_frames f ON f.id=s.frame WHERE rev=? AND f.site=? AND samples IS NOT NULL
                ORDER BY frame""",
            (self.rev, SITE),
        ):
            self.merge(frame, json.loads(raw))
        c.db.on_scan_clear = self.clear
        self.thread = threading.Thread(
            target=self.work, name="site-overlay", daemon=True
        )
        self.thread.start()
        c.db.on_scan_frame = self.schedule
        for (run,) in db.execute(
            "SELECT DISTINCT run FROM route_frames f WHERE site=? AND id>=? AND NOT EXISTS (SELECT 1 FROM scan_observations WHERE rev=? AND frame=f.id)",
            (SITE, self.first, self.rev),
        ):
            self.schedule(SITE, run)

    def retain(self, site, run, key, jpeg):
        """Under console lock, keep a bounded number of source exposures in RAM."""
        if site == SITE and not self.closed:
            self.originals[run, key] = jpeg
            if len(self.originals) > 6:
                self.originals.pop(next(iter(self.originals)))

    def schedule(self, site, run):
        if site == SITE and run and run not in self.pending:
            self.pending.append(run)
            self.ready.set()

    def close(self):
        self.closed = True
        self.ready.set()

    def sectors(self, site, run, pose):
        if site != SITE or self.layer is None or not pose:
            return
        rows = self.latest.get(run)
        if not rows:
            return
        from dense_nav import align

        transform, _ = align(list(rows), pose)
        if transform:
            return self.layer.sectors(transform, pose)

    def project(self, grid, site, run, pose):
        from dense_nav import align

        grid.detach_survey()
        if site != SITE:
            return dict(reason="site")
        if self.layer is None:
            return dict(reason=self.layer_state)
        rows = self.c.db.db.execute(
            """SELECT f.id,x,y,yaw,fix FROM route_frames f
               LEFT JOIN scan_observations s ON f.id=s.frame AND s.rev=?
               WHERE f.site=? AND f.run=? AND f.id>=? ORDER BY f.id DESC LIMIT 9""",
            (self.rev, site, run, self.first),
        ).fetchall()
        try:
            fixes = [
                (i, x, y, a, json.loads(raw) if raw else None)
                for i, x, y, a, raw in reversed(rows)
            ]
            t, reason = align(fixes, pose)
        except (ValueError, TypeError):
            return dict(reason="invalid")
        if not t:
            return dict(reason=reason)
        result = self.layer.attach(grid, t, self.rev)
        if grid.survey:
            grid.aligned_at = pose
            grid.last_frame = rows[0][0]
            result["frame"] = rows[0][0]
            errors = [
                math.dist(t.point(x, y), fix[:2])
                for _, x, y, _, fix in fixes
                if fix and len(fix) == 4 and fix[3] >= 16
            ]
            result.update(
                survey_version=self.rev,
                transform_xy_yaw=[t.x, t.y, t.yaw],
                recent_errors_m=[round(err, 3) for err in errors],
            )
        return result

    def consistent(self, grid, run, pose):
        # Only compare raw, independent recent PnP fixes in the control loop.
        _, _, rev, t = grid.survey
        if rev != self.rev or not self.layer or self.layer.revision != rev:
            return False
        updates = self.latest.get(run, ())
        if updates and updates[-1][0] > grid.last_frame:
            from dense_nav import align

            fresh, _ = align(list(updates), pose)
            if fresh:
                if (
                    math.dist(fresh.point(pose.x, pose.y), t.point(pose.x, pose.y))
                    > 0.30
                    or abs(math.remainder(t.yaw - fresh.yaw, math.tau)) > 0.10
                ):
                    return False
                grid.aligned_at = pose
                grid.last_frame = updates[-1][0]
        return pose.distance(grid.aligned_at) < 2.5

    def work(self):
        if os.getenv("LIGHTRUA_DENSE_NAV", "1") == "0":
            self.layer_state = "disabled"
        else:
            try:
                from dense_nav import Survey

                self.layer = Survey.load(self.root, self.info)
                self.layer_state = "ready"
            except (
                OSError,
                KeyError,
                ValueError,
                TypeError,
                ArithmeticError,
                cv2.error,
            ):
                self.layer_state = "invalid"
                log.warning("底图导航层不可用，保留原规划")
        locator = prev = None
        while True:
            self.ready.wait()
            with self.c.lock:
                if self.closed:
                    return
                if not self.pending:
                    self.ready.clear()
                    continue
                run = self.pending.popleft()
                frame = self.c.db.db.execute(
                    """SELECT id,x,y,yaw,jpeg FROM route_frames f
                   WHERE site=? AND run=? AND NOT EXISTS
                   (SELECT 1 FROM scan_observations WHERE rev=? AND frame=f.id)
                   ORDER BY id LIMIT 1""",
                    (SITE, run, self.rev),
                ).fetchone()
                if not frame:
                    continue
                key, x, y, yaw, jpeg = frame
                jpeg = self.originals.pop((run, key), jpeg)
            try:
                if locator is None:
                    locator = ScanLocator(self.root / "localize.npz")
                found = locator.fix(jpeg) if jpeg else None
                fix = found[0] if found else None
                samples = []
                if found and key >= self.first:
                    row = (x, y, yaw, fix)
                    if prev and prev[0] == run and agree(prev[1], row):
                        samples = locator.observe(prev[2], found[1], jpeg)
                    prev = (run, row, found[1])
            except Exception:
                log.exception("场地图定位失败，保留原底图")
                fix, samples = None, []
            with self.c.lock:
                if self.closed:
                    return
                db = self.c.db.db
                with db:
                    saved = db.execute(
                        """INSERT OR IGNORE INTO scan_observations
                       SELECT ?,id,?,? FROM route_frames WHERE site=? AND run=? AND id=?""",
                        (
                            self.rev,
                            json.dumps(fix),
                            json.dumps(samples) if samples else None,
                            SITE,
                            run,
                            key,
                        ),
                    )
                if saved.rowcount:
                    self.latest.setdefault(run, deque(maxlen=9)).append(
                        (key, x, y, yaw, fix)
                    )
                    if len(self.latest) > 8:
                        self.latest.pop(next(iter(self.latest)))
                if saved.rowcount and samples:
                    self.merge(key, samples)
                self.version += 1
                self.schedule(SITE, run)

    def clear(self, site):
        if site == SITE:
            self.latest.clear()
            self.originals.clear()
            self.voxels.clear()
            self.changes += 1
            self.version += 1

    def merge(self, frame, points):
        # One colour sample per 5 cm cell. Older jobs cannot replace newer evidence.
        for point in points:
            key = tuple(round(x * 20) for x in point[:3])
            if key not in self.voxels or frame >= self.voxels[key][0]:
                self.voxels[key] = (frame, point)
        self.changes += 1

    def samples(self):
        return [point for frame, point in self.voxels.values()]

    def decorate(self, data):
        if data["site"] != SITE:
            return data
        rows = []
        missing = False
        for x, y, yaw, raw in self.c.db.db.execute(
            """SELECT x,y,yaw,fix FROM route_frames f
            LEFT JOIN scan_observations s ON s.frame=f.id AND s.rev=?
            WHERE f.site=? AND run=? ORDER BY id""",
            (self.rev, SITE, data["run"]),
        ):
            missing |= raw is None
            rows.append((x, y, yaw, json.loads(raw) if raw else None))
        if missing:
            self.schedule(SITE, data["run"])
        return overlay(
            data,
            rows,
            dict(
                deepcopy(self.info), pending=missing, version=self.changes, added=len(self.voxels)
            ),
        )
