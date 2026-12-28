"""Local, metric route planning at a stationary task boundary. No motor access."""

import base64
import json
import math

import cv2
import networkx as nx
import numpy as np

from trail import Guide, Mark, Pose


def path_id(guide):
    """Stable within a run. Cursor changes are not path changes."""
    import hashlib

    if not guide:
        return None
    path = [(m.id, m.node, round(m.pose.x, 3), round(m.pose.y, 3)) for m in guide.path]
    return hashlib.sha256(
        json.dumps([type(guide).__name__, path]).encode()
    ).hexdigest()[:16]


def point(m):
    return m.pose.x, m.pose.y


def shortcut_decision(
    baseline, candidate, origin_ok, destination_ok, *, baseline_clear=True
):
    """Rank the survey shortcut, without authorizing any command or erasing obstacles."""
    if not origin_ok:
        return "origin_conflict"
    if not destination_ok:
        return "endpoint_conflict"
    if candidate is None:
        return "disconnected"
    if baseline is None:
        return "connection"
    if baseline - candidate > Costmap.resolution:
        return "shorter"
    return "no_gain" if baseline_clear else "detour"


class Costmap:
    """Robot-centre samples are separate from raw, uninflated floor evidence."""

    resolution = 0.10

    def __init__(self, points):
        lo = np.floor(np.min(points, axis=0) / self.resolution) - 15
        hi = np.ceil(np.max(points, axis=0) / self.resolution) + 15
        if not np.isfinite([lo, hi]).all() or max(hi - lo) > 380:
            raise ValueError("route outside planning window")
        self.origin = lo * self.resolution
        shape = tuple((hi - lo + 1).astype(int)[::-1])
        self.measured = np.zeros(shape, np.uint8)
        self.centre = np.zeros_like(self.measured)
        self.floor = np.zeros_like(self.measured)
        self.obstacles = np.zeros_like(self.measured)
        self.excluded = np.zeros_like(self.measured)
        self.sources = []
        self.exclusions = {}
        self.survey = None
        self.extra = np.zeros_like(self.floor)
        self.crossed = set()
        self._overlay = None

    def attach_survey(self, floor, block, revision, transform):
        self.detach_survey()
        self.survey = (self.floor.copy(), self.obstacles.copy(), revision, transform)
        self.floor |= floor
        self.obstacles |= block
        self.extra = self.free() & ~self.measured & ~self.survey[0]
        self.sources.append("survey/" + revision)
        self._overlay = None

    def detach_survey(self):
        if self.survey:
            self.floor, self.obstacles, rev, _ = self.survey
            self.sources.remove("survey/" + rev)
            self.survey = self._overlay = None
            self.extra.fill(0)
            self.crossed.clear()

    def survey_cells(self, points):
        if not self.survey:
            return 0
        used = np.zeros_like(self.extra)
        for a, b in zip(points, points[1:]):
            cv2.line(used, self.cell(a), self.cell(b), 1, 1)
        return int((used & self.extra & self.free()).sum())

    def cell(self, p):
        return tuple(
            np.rint((np.asarray(p) - self.origin) / self.resolution)
            .astype(int)
            .tolist()
        )

    def xy(self, c):
        return tuple((self.origin + np.array(c) * self.resolution).tolist())

    def add_track(self, points):
        self._overlay = None
        for a, b in zip(points, points[1:]):
            if math.dist(a, b) <= 1.35:
                cv2.line(self.measured, self.cell(a), self.cell(b), 1, 2)
                cv2.line(self.centre, self.cell(a), self.cell(b), 1, 1)

    def add_cloud(self, points):
        """Only accept a dominant horizontal ground band in camera-relative Z."""
        p = np.asarray(points, dtype=float)
        if not p.size:
            return
        p = p[np.isfinite(p).all(axis=1)]
        z = p[:, 2]
        band = (z >= -0.82) & (z <= -0.33)
        if band.sum() < 80:
            return
        level = np.median(z[band])
        x, y = (
            np.floor((p[:, :2] - self.origin) / self.resolution + 0.500001)
            .astype(int)
            .T
        )
        rows, cols = self.floor.shape
        valid = (x >= 0) & (y >= 0) & (x < cols) & (y < rows)

        def counts(mask):
            m = mask & valid
            return np.bincount(y[m] * cols + x[m], minlength=rows * cols).reshape(
                rows, cols
            )

        # Depth scale drifts between views. Fit a local ground height, reject
        # large relief within a footprint, and leave holes as unknown.
        mask = valid & band
        n = counts(band)
        sums = np.bincount(
            y[mask] * cols + x[mask], weights=z[mask], minlength=rows * cols
        ).reshape(rows, cols)
        ground = (sums / np.maximum(1, n)).astype(np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        upper = cv2.dilate(np.where(n, ground, -2.0).astype(np.float32), kernel)
        lower = cv2.erode(np.where(n, ground, 2.0).astype(np.float32), kernel)
        observed = (
            (n >= 2) & (np.abs(ground - level) < 0.16) & (upper - lower < 0.11)
        ).astype(np.uint8)
        self.floor[
            cv2.distanceTransform(observed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > 4
        ] = 1
        base = np.full_like(z, level)
        base[valid] = np.minimum(
            level + 0.08, np.maximum(level - 0.15, lower[y[valid], x[valid]])
        )
        obstacles = (counts((z > base + 0.14) & (z < base + 1.05)) > 0).astype(np.uint8)
        self.obstacles |= cv2.dilate(
            obstacles, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        self._overlay = None

    def exclude(self, p):
        cv2.circle(self.excluded, self.cell(p), 4, 1, -1)
        self._overlay = None

    def rejoin(self, rows, pose):
        """Recover an offset through the just-recorded odometry trace only."""
        tail = []
        for row in reversed(rows):
            sample = Pose.from_row(row)
            if not tail:
                if sample.distance(pose) > 0.08:
                    return False
            elif not (
                0 < tail[-1]["t"] - row["t"] <= 0.15
                and sample.distance(Pose.from_row(tail[-1])) <= 0.100001
            ):
                break
            x, y = self.cell((sample.x, sample.y))
            h, w = self.floor.shape
            if (
                not (0 <= x < w and 0 <= y < h)
                or self.excluded[y, x]
                or self.obstacles[y, x]
            ):
                break
            tail.append(row)
            # The tolerance rim is not a route seed. Reach a cell A* can
            # actually use before committing any of the new track.
            if self.centre[y, x] or self.floor[y, x]:
                self.add_track([(p["x"], p["y"]) for p in tail])
                return bool(self.permits(pose))
        return False

    def permits(self, pose):
        x, y = self.cell((pose.x, pose.y))
        h, w = self.floor.shape
        return (
            0 <= x < w
            and 0 <= y < h
            and (self.measured[y, x] or self.floor[y, x])
            and not (self.excluded[y, x] or self.obstacles[y, x])
        )

    def free(self):
        return (self.floor | self.measured) & ~(self.obstacles | self.excluded)

    def overlay(self):
        if self._overlay is None:
            rgba = np.zeros((*self.floor.shape, 4), np.uint8)
            rgba[self.floor > 0] = (166, 172, 28, 105)
            rgba[self.measured > 0] = (102, 156, 12, 165)
            rgba[self.obstacles > 0] = (58, 98, 227, 110)
            rgba[self.excluded > 0] = (65, 48, 206, 215)
            h, w = self.floor.shape
            self._overlay = dict(
                bounds=[self.xy((-0.5, -0.5)), self.xy((w - 0.5, h - 0.5))],
                png="data:image/png;base64,"
                + base64.b64encode(cv2.imencode(".png", rgba[::-1])[1]).decode(),
                resolution=self.resolution,
                cells=int(self.free().sum()),
                sources=self.sources,
            )
        return self._overlay

    # String pulling only through observed cells. Include both sides of
    # each diagonal transition to prevent clipping obstacle corners.
    def visible(self, p, q, free, seeds):
        steps = max(1, math.ceil(math.dist(p, q) * 4 / self.resolution))
        xy = np.rint(
            (np.linspace(p, q, steps + 1) - self.origin) / self.resolution
        ).astype(int)
        x, y = xy.T
        h, w = free.shape
        return bool(
            x.min() >= 0
            and y.min() >= 0
            and x.max() < w
            and y.max() < h
            and free[y, x].all()
            and free[y[1:], x[:-1]].all()
            and free[y[:-1], x[1:]].all()
            and (
                seeds is None
                or np.linalg.norm(np.subtract(p, q)) <= 0.15
                or np.max(np.diff(np.flatnonzero(seeds[y, x])), initial=0) <= 6
            )
        )

    def supports_shortcut(self, path):
        if not self.survey:
            return True
        free = self.free()
        return all(
            self.visible(point(a), point(b), free, None) for a, b in zip(path, path[1:])
        )

    def home_obstructed(self, pose, home):
        """Check the known portion of a bearing, even after leaving the map bounds."""
        if not (self.obstacles.any() or self.excluded.any()):
            return False
        h, w = self.floor.shape
        hit, a, b = cv2.clipLine(
            (0, 0, w, h), self.cell((pose.x, pose.y)), self.cell((home.x, home.y))
        )
        return hit and not self.visible(
            self.xy(a), self.xy(b), (self.obstacles | self.excluded) == 0, None
        )

    def home_bearing(self, pose, home):
        """Report known obstructions separately from missing floor observations."""
        start, end = (pose.x, pose.y), (home.x, home.y)
        if self.home_obstructed(pose, home):
            return "blocked"
        free = self.free()
        if self.visible(start, end, free, free & (self.centre | self.floor)):
            return "observed"
        return "unknown"

    def uses_new_floor(self, path):
        """A loaded cloud may be far away from the actual A* route."""
        if not self.sources:
            return False
        return any(
            not self.visible(point(a), point(b), self.measured, None)
            for a, b in zip(path, path[1:])
        )

    def plan(self, start, end):
        free = self.free()
        # Feedback has a one-cell tolerance; that tolerance does not join
        # two parallel tracks. Only actual centre lines can seed A*.
        seeds = free & (self.centre | self.floor)
        cells = set(zip(*np.nonzero(seeds)[::-1]))
        a, b = self.cell(start), self.cell(end)
        if a not in cells or b not in cells or a == b:
            return
        clearance = cv2.distanceTransform(free, cv2.DIST_L2, 5)
        graph = nx.Graph()
        graph.add_nodes_from(cells)
        for x, y in cells:
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                v = x + dx, y + dy
                if v not in cells or (
                    dx and dy and (not free[y, x + dx] or not free[y + dy, x])
                ):
                    continue
                cost = 1 + 0.18 / max(
                    1, float(min(clearance[y, x], clearance[y + dy, x + dx]))
                )
                if not (self.measured[y, x] and self.measured[y + dy, x + dx]):
                    cost += 0.12
                graph.add_edge((x, y), v, weight=math.hypot(dx, dy) * cost)
        try:
            raw = nx.astar_path(graph, a, b, heuristic=math.dist)
        except nx.NetworkXNoPath:
            return

        points = [start, *[self.xy(c) for c in raw[1:-1]], end]
        result = [start]
        i = 0
        while i < len(points) - 1:
            for j in range(min(len(points) - 1, i + 21), i, -1):
                chord = math.dist(points[i], points[j])
                if (
                    chord <= 2.1
                    and sum(
                        math.dist(u, v)
                        for u, v in zip(points[i:j], points[i + 1 : j + 1])
                    )
                    <= chord * 1.20 + 0.06
                    and self.visible(points[i], points[j], free, seeds)
                ):
                    break
            else:
                return
            result.append(points[j])
            i = j
        return result


def unpack(ply):
    body = (ply or b"").partition(b"end_header\n")[2]
    if body and len(body) % 15 == 0:
        return np.frombuffer(body, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])[
            "xyz"
        ].astype(float)


def preview(db, site, run, track):
    """Diagnostic overlay only. Evidence for planning goes through build_grid."""
    if not run or not track:
        return
    row = db.execute(
        "select info,ply from sfm_maps where site=? and run=?", (site, run)
    ).fetchone()
    if (
        not row
        or json.loads(row[0]).get("environment", {}).get("fusion") != "parallax-v2"
    ):
        return
    cloud = unpack(row[1])
    if cloud is None:
        return
    try:
        g = Costmap(track)
    except ValueError:
        return
    g.add_track(track)
    g.add_cloud(cloud)
    return g.overlay()


def measured_loop(guide, trail):
    """The same trip's completed return may give a shorter approach on revisit."""
    if not guide.forward or len(guide.path) < 2 or not trail:
        return ()
    start, end = guide.path[0], guide.path[-1]
    if (
        not start.node
        or not end.node
        or start.node == end.node
        or trail[-1].node != start.node
    ):
        return ()
    if start.pose.distance(trail[-1].pose) > 0.35 or end not in trail:
        return ()
    i = trail.index(end)
    if trail[i + 1 - len(guide.path) : i + 1] != guide.path:
        return ()
    leg = trail[i:]
    if len(leg) < 3 or any(m.node is not None for m in leg[1:-1]):
        return ()
    if any(
        a.id >= b.id or not a.pose.distance(b.pose) <= 1.35
        for a, b in zip(leg, leg[1:])
    ):
        return ()
    return list(map(point, leg))


def build_grid(db, site, run, path, refs, *, loop=()):
    """Use only fresh direct PnP registrations, not aliases or odometry holds."""
    points = list(map(point, path))
    # add_track skips each discontinuity. Other connected components can
    # still reach home via a measured crossing, floor or a registered map.
    if len(points) < 2:
        return
    try:
        g = Costmap([*points, *loop])
    except ValueError:
        if loop:
            return build_grid(db, site, run, path, refs)
        return
    g.add_track(points)
    if loop:
        g.add_track(loop)
    from spatial import history_evidence

    for ref in sorted(refs):
        row = db.execute(
            """select r.x,r.y,r.yaw,m.info,m.ply from map_registration r
              join sfm_maps m on m.site=r.site and m.run=r.reference
              where r.site=? and r.run=? and r.reference=?""",
            (site, run, ref),
        ).fetchone()
        if not row:
            g.exclusions[ref] = "registration"
            continue
        x, y, yaw, info, ply = row
        if json.loads(info).get("environment", {}).get("fusion") != "parallax-v2":
            g.exclusions[ref] = "fusion"
            continue
        if not history_evidence(db, site, ref):
            g.exclusions[ref] = "unverified"
            continue
        if db.execute(
            """select 1 from usable_passages p join blocked b on p.site=b.site
             and ((p.a=b.a and p.b=b.b) or (p.a=b.b and p.b=b.a)) where p.site=? and p.run=?""",
            (site, ref),
        ).fetchone():
            g.exclusions[ref] = "closed"
            continue
        cloud = unpack(ply)
        if cloud is None:
            g.exclusions[ref] = "invalid"
            continue
        a, b = math.cos(yaw), math.sin(yaw)
        cloud[:, :2] = cloud[:, :2] @ np.array([[a, b], [-b, a]]) + [x, y]
        g.add_cloud(cloud)
        g.sources.append(ref)
    return g


class GridGuide(Guide):
    """Virtual waypoints are geometry, never image IDs or arrival evidence."""

    def lookahead(self, pose, lead=1.1):
        target = super().lookahead(pose, lead)
        if self.target >= len(self.path) - 1 or self.target != self.cursor or lead < 1:
            return target
        corner = self.path[self.target].pose
        after = self.path[self.target + 1].pose
        d = pose.distance(corner)
        length = corner.distance(after)
        if d >= lead or length < 0.01 or self.path[self.target].node:
            return target
        k = min(1.0, (lead - d) / length)
        ahead = Pose(
            corner.x + k * (after.x - corner.x),
            corner.y + k * (after.y - corner.y),
            after.yaw,
        )
        free = self.grid.free()
        if self.grid.visible(
            (pose.x, pose.y),
            (ahead.x, ahead.y),
            free,
            free & (self.grid.centre | self.grid.floor),
        ):
            return ahead
        return target

    def rounded(self, pose):
        # An anonymous corner can be cut only when it is already abeam,
        # the next edge is in front and its entire chord has floor support.
        i = self.target
        if i != self.cursor or i + 1 >= len(self.path) or self.path[i].node is not None:
            return False
        a, b = self.path[i].pose, self.path[i + 1].pose
        if pose.distance(a) > 0.55 or pose.distance(b) <= 0.65:
            return False
        angle = math.atan2(b.y - pose.y, b.x - pose.x)
        if abs(math.remainder(angle - pose.yaw, math.tau)) > math.radians(25):
            return False
        if (pose.x - a.x) * (b.x - a.x) + (pose.y - a.y) * (b.y - a.y) <= 0:
            return False
        free = self.grid.free()
        return self.grid.visible(
            (pose.x, pose.y),
            (b.x, b.y),
            free,
            free & (self.grid.centre | self.grid.floor),
        )

    def continue_edge(self, pose, previous):
        if previous == self.target and self.rounded(pose):
            self.target = self.cursor = previous + 1
            self.turns = 0
            return True
        # Geometry from the planner is valid from the planned waypoint. The
        # actual base may be offset, so check its own chord against the grid.
        before = self.cursor, self.target, self.turns
        if not (
            super().continue_edge(pose, previous) or self.roll_dense(pose, previous)
        ):
            return False
        free = self.grid.free()
        seeds = free & (self.grid.centre | self.grid.floor)
        if self.grid.visible(
            (pose.x, pose.y), point(self.path[self.target]), free, seeds
        ):
            return True
        self.cursor, self.target, self.turns = before
        return False

    def reconnect(self, pose):
        return None

    def hint(self, pose):
        # Do not look across an unobserved bend using Guide's 65cm capture radius.
        if self.cursor < len(self.path) - 1 and (
            pose.distance(self.path[self.cursor].pose) <= 0.18 or self.rounded(pose)
        ):
            self.cursor += 1
            self.turns = 0
        self.target = self.cursor
        return self.target_hint(pose)

    def reached(self, pose):
        if self.target == len(self.path) - 1:
            return self.terminal_near(pose) or self.needs_alignment(pose)
        return pose.distance(self.path[self.target].pose) <= 0.18 or self.rounded(pose)

    @classmethod
    def make(cls, grid, start, end, refine=True):
        points = grid.plan(point(start), point(end))
        if not points:
            return
        path = [start]
        for i, ((x, y), (u, v)) in enumerate(zip(points[1:], points[2:]), 1):
            path.append(Mark(-i, Pose(x, y, math.atan2(v - y, u - x)), None))
        guide = cls([*path, end], forward=True)
        guide.grid = grid
        guide.refine_goal = refine
        return guide
