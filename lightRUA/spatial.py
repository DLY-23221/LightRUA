"""Sparse site map. Transfer observations only through verified frame transforms."""

import json
import math
import re
from itertools import combinations

import cv2
import networkx as nx
import experience
import numpy as np

from atlas import display, fit, goal_key, transforms
from exploration import bearing
from odometry import wrap


def retrace(text):
    route = r"(?:原路|(?:沿着?|按照?|走)(?:原来?的?(?:路线|路径|路)|来路|去程|(?:刚才|走过|来时|之前走过)的?(?:路线|路径|路)))"
    positive = re.sub(
        r"(?:不必|无需|不用|不需要|不要求|不要|不)再?"
        + route
        + r"|(?:do not|don't|don't need to|no need to)\s+retrace",
        "",
        text,
        flags=re.I,
    )
    return bool(re.search(route + r"|retrace", positive, re.I))


def history_evidence(db, site, run, destination=None):
    """Explicit reviews take precedence. Otherwise require autonomous arrival evidence."""
    if db.execute(
        """SELECT 1 FROM demos WHERE site=? AND run=?
        UNION ALL SELECT 1 FROM rejected_visits WHERE site=? AND run=?""",
        (site, run, site, run),
    ).fetchone():
        return False
    row = db.execute(
        "select data from assessments where site=? and run=?", (site, run)
    ).fetchone()
    if row:
        label = json.loads(row[0])
        if (
            label.get("outcome") != "success"
            or label.get("collision") is not False
            or label.get("interventions") != 0
            or label.get("corrections")
        ):
            return False
        # A separately reviewed mapping trip need not contain a named stop.
        if destination is None:
            return True
        return bool(
            db.execute(
                "select 1 from usable_passages where site=? and run=? and (? is null or b=?)",
                (site, run, destination, destination),
            ).fetchone()
        )
    records = db.execute(
        """
        SELECT e.data,p.first,p.last FROM usable_passages p JOIN run_events e USING(site,run)
        WHERE p.site=? AND p.run=? AND (? IS NULL OR p.b=?)
        AND json_extract(e.data,'$.kind')='verified'
        AND json_extract(e.data,'$.node')=p.b
        """,
        (site, run, destination, destination),
    )
    for data, first, last in records:
        event = json.loads(data)
        if event.get("task_kind") in ("go", "return", "revisit"):
            return True
        if event.get("task_kind") is not None or not event.get("goal"):
            continue
        # Old journals lacked task_kind. Require a matching measured arrival,
        # a named sightline and a positive terminal report from the SAME trial.
        step = event.get("step")
        if type(step) is not int or event.get("completed") != step + 1:
            continue
        from navigation import landmark_goal

        if not db.execute(
            """SELECT 1 FROM trusted_visits v
            JOIN map_rays r USING(site,run,step)
            JOIN route_frames f USING(site,run,node)
            JOIN passage_frames p USING(site,run)
            WHERE v.site=? AND v.run=? AND v.step=? AND v.node=?
            AND v.alias=? AND r.goal=v.alias AND f.id=? AND f.event='place'
            AND p.first=? AND p.last=f.id AND json_array_length(p.frames)>=2
            AND json_extract(p.frames,'$[0]')=p.first AND json_extract(p.frames,'$[#-1]')=p.last""",
            (site, run, step, event["node"], landmark_goal(event["goal"]), last, first),
        ).fetchone():
            continue
        terminal = json.loads(
            db.execute(
                "select data from run_events where site=? and run=? order by id desc limit 1",
                (site, run),
            ).fetchone()[0]
        )
        if (
            terminal.get("kind") == "finish"
            and not terminal.get("initial_message")
            and terminal.get("message")
            in ("各段已通过视觉核验", "各段已完成 · 已核对出发航向并停稳")
            and not db.execute(
                """select 1 from run_events where site=? and run=?
                and json_extract(data,'$.kind') in ('feedback_fault','teleop','takeover','collision','exception','link_down')""",
                (site, run),
            ).fetchone()
        ):
            return True
    return False


def path_length(path):
    return sum(a.pose.distance(b.pose) for a, b in zip(path, path[1:]))


def simplify_return(path, text):
    """Cut out-and-back loops only where two measured legs actually overlap.
    Edges refer to real frames in a single odometry epoch, in return order.
    """
    if len(path) < 5 or retrace(text):
        return path
    graph = nx.DiGraph()
    for i, (a, b) in enumerate(zip(path, path[1:])):
        graph.add_edge(i, i + 1, weight=a.pose.distance(b.pose))
    for i, (start, end) in enumerate(zip(path, path[1:])):
        a, b = start.pose, end.pose
        length = a.distance(b)
        if not 0.3 <= length <= 1.35:
            continue
        ux, uy = (b.x - a.x) / length, (b.y - a.y) / length
        # Do not skip named places, bridge missing samples or join a crossing.
        for j in range(i + 1, len(path) - 1):
            if path[j].node or graph[j][j + 1]["weight"] > 1.35:
                break
            if j < i + 3:
                continue
            p, q = path[j].pose, path[j + 1].pose
            along = (p.x - a.x) * ux + (p.y - a.y) * uy
            if (
                not 0 <= along <= length
                or abs((p.x - a.x) * uy - (p.y - a.y) * ux) > 0.15
            ):
                continue
            other = p.distance(q)
            if (
                not 0.3 <= other <= 1.35
                or (q.x - p.x) * ux + (q.y - p.y) * uy > -0.75 * other
            ):
                continue
            # Require a second sample to support a shared corridor.
            if (
                abs((q.x - p.x) * (a.y - p.y) - (q.y - p.y) * (a.x - p.x))
                > 0.30 * other
            ):
                continue
            graph.add_edge(i, j, weight=a.distance(p) + 0.65)
    indices = nx.dijkstra_path(graph, 0, len(path) - 1)
    short = [path[i] for i in indices]
    return short if path_length(short) + 1.5 < path_length(path) else path


def smooth_corridor(path, text):
    """Simplify small oscillations inside the recorded strip. No free-space inference."""
    if len(path) < 3 or retrace(text):
        return path
    graph = nx.DiGraph()
    for i, mark in enumerate(path[:-1]):
        a = mark.pose
        graph.add_edge(i, i + 1, weight=a.distance(path[i + 1].pose) + 0.04)
        if a.distance(path[i + 1].pose) > 1.35:
            continue
        for j in range(i + 2, min(i + 6, len(path))):
            b = path[j].pose
            if path[j - 1].node or path[j - 1].pose.distance(b) > 1.35:
                break
            length = a.distance(b)
            if not 0.35 <= length <= 2.5:
                continue
            ux, uy = (b.x - a.x) / length, (b.y - a.y) / length
            prev = 0
            for sample in path[i + 1 : j]:
                dx, dy = sample.pose.x - a.x, sample.pose.y - a.y
                progress = dx * ux + dy * uy
                if (
                    not prev - 0.08 <= progress <= length + 0.02
                    or abs(dx * uy - dy * ux) > 0.12
                ):
                    break
                prev = max(prev, progress)
            else:
                graph.add_edge(i, j, weight=length + 0.04)
    return [path[i] for i in nx.dijkstra_path(graph, 0, len(path) - 1)]


def intersect(rows):
    # RANSAC over all pairs in a small, bounded set. Reject weak baselines,
    # divergent rays and competing modes instead of guessing object depth.
    if len(rows) < 2:
        return
    origins = np.array([r[:2] for r in rows])
    angles = np.array([r[2] for r in rows])
    rays = np.column_stack([np.cos(angles), np.sin(angles)])
    normals = np.column_stack([-np.sin(angles), np.cos(angles)])
    offsets = (normals * origins).sum(axis=1)

    def support(xy):
        diff = xy - origins
        d = (diff * rays).sum(axis=1)
        err = abs((diff * normals).sum(axis=1))
        return (d >= 0.4) & (d <= 15) & (err < d * 0.105)

    candidates = []
    for i, j in combinations(range(len(rows)), 2):
        if (
            np.linalg.norm(origins[i] - origins[j]) < 0.45
            or abs(math.sin(angles[i] - angles[j])) < 0.20
        ):
            continue
        xy = np.linalg.solve(normals[[i, j]], offsets[[i, j]])
        ok = support(xy)
        if ok[i] and ok[j] and ok.sum() * 2 > len(rows):
            candidates.append((int(ok.sum()), xy, ok))
    if not candidates:
        return
    n, xy, ok = max(candidates, key=lambda c: c[0])
    if any(
        count == n and np.linalg.norm(point - xy) > 0.8
        for count, point, _ in candidates
    ):
        return
    xy = np.linalg.lstsq(normals[ok], offsets[ok], rcond=None)[0]
    if support(xy).sum() >= n:
        return xy.round(2).tolist(), n


FEATURES = 400


def features(jpeg):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    h, w = image.shape
    image = cv2.resize(image, (384, round(384 * h / w)), interpolation=cv2.INTER_AREA)
    # Occluding chassis at the right edge of this camera.
    mask = np.zeros_like(image)
    mask[:, 8:288] = 255
    keys, desc = cv2.ORB_create(nfeatures=FEATURES, edgeThreshold=14).detectAndCompute(
        image, mask
    )
    if desc is not None and len(keys) >= 15:
        return np.float32([k.pt for k in keys]), desc


def score(query, coords, desc):
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(query[1], desc, k=2)
    pairs = [a for a, b in matches if a.distance < 0.74 * b.distance]
    if len(pairs) < 14:
        return 0
    src = query[0][[m.queryIdx for m in pairs]]
    dst = coords[[m.trainIdx for m in pairs]]
    _, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3)
    if inliers is None or inliers.sum() < max(12, len(pairs) * 0.5):
        return 0
    if np.any(np.ptp(src[inliers.ravel() > 0], axis=0) < 40):
        return 0
    return int(inliers.sum())


def distinct_edge(ends, others):
    """Both views must beat the strongest competing section."""
    return bool(
        len(ends) == 2
        and others
        and min(ends) >= 24
        and min(ends) >= 1.6 * max(others) + 6
    )


def matches_edge(jpeg, ends, others):
    query = features(jpeg)
    if not query or not others:
        return False
    votes = []
    for ref in ends + others:
        data = features(ref) if ref else None
        if not data:
            return False
        votes.append(score(query, *data))
    return distinct_edge(votes[:2], votes[2:])


class SequenceCache:
    """One mission, immutable route_frames IDs. Never cache a pose or decision."""

    def __init__(self):
        self.keys = {}
        self.pairs = {}

    def retain(self, recent, history):
        current = {r[0] for r in recent}
        old = {r[0] for rows in history.values() for r in rows}
        self.keys = {k: v for k, v in self.keys.items() if k in current or k in old}
        self.pairs = {
            k: v for k, v in self.pairs.items() if k[0] in current and k[1] in old
        }

    def encode(self, row):
        if row[0] not in self.keys:
            self.keys[row[0]] = features(row[4])
        return self.keys[row[0]]

    def compare(self, a, q, b, d):
        key = a[0], b[0]
        if key not in self.pairs:
            self.pairs[key] = score(q, *d)
        return self.pairs[key]


def match_sequences(recent, history, cache=None):
    if cache is not None:
        cache.retain(recent, history)

    def encode(rows):
        return [
            (row[:4], f)
            for row in rows
            if row[4]
            and (f := cache.encode(row) if cache is not None else features(row[4]))
            is not None
        ]

    current = encode(recent)
    result = {}
    if len(current) < 3:
        return result
    for trip, rows in history.items():
        old = encode(rows)
        if len(old) < 3:
            continue
        matrix = np.array(
            [
                [
                    cache.compare(a, q, b, d) if cache is not None else score(q, *d)
                    for b, d in old
                ]
                for a, q in current
            ]
        )
        pairs = []
        for i, row in enumerate(matrix):
            j = int(row.argmax())
            if (
                row[j] < 40
                or matrix[:, j].argmax() != i
                or np.partition(row, -2)[-2] > 0.8 * row[j]
            ):
                continue
            pairs.append((old[j][0], current[i][0]))
        if len(pairs) < 3:
            continue
        t = fit([(a[1:3], b[1:3]) for a, b in pairs])
        if not t:
            continue
        good = [
            (a[0], b[0])
            for a, b in pairs
            if math.dist(t.point(*a[1:3]), b[1:3]) <= 0.45
            and abs(wrap(a[3] + t.yaw - b[3])) < 0.32
        ]
        if len(good) >= 3 and all(a[0] < b[0] for a, b in zip(good, good[1:])):
            result[trip] = t, good
    return result


class SpatialMap:
    @classmethod
    def reader(cls, db):
        """Query an existing schema without running migrations."""
        obj = cls.__new__(cls)
        obj.db = db
        return obj

    def __init__(self, db):
        self.db = db
        db.executescript("""
        CREATE TABLE IF NOT EXISTS sfm_maps(site TEXT,run TEXT,info TEXT,features BLOB,ply BLOB,preview TEXT,PRIMARY KEY(site,run));
        CREATE TABLE IF NOT EXISTS map_registration(site TEXT,run TEXT,reference TEXT,x REAL,y REAL,yaw REAL,pairs TEXT,PRIMARY KEY(site,run,reference));
        CREATE TABLE IF NOT EXISTS map_aliases(site TEXT,frame INTEGER,anchor INTEGER,PRIMARY KEY(site,frame));
        CREATE TABLE IF NOT EXISTS rejected_visits(
            site TEXT,run TEXT,step INTEGER,node INTEGER,reason TEXT NOT NULL,
            PRIMARY KEY(site,run,step));
        CREATE TABLE IF NOT EXISTS map_rays(site TEXT,run TEXT,step INTEGER,goal TEXT,stamp REAL,x REAL,y REAL,angle REAL,PRIMARY KEY(site,run,step,goal,stamp));
        CREATE TABLE IF NOT EXISTS map_anchors(site TEXT,run TEXT,frame INTEGER,node INTEGER,coords BLOB,descriptors BLOB,PRIMARY KEY(site,frame));
        CREATE INDEX IF NOT EXISTS anchor_lookup ON map_anchors(site,node,frame);
        """)

    @staticmethod
    def sequences(db, site, run):
        # Bounded reads under the console lock. Feature work is done at rest outside it.
        def rows(trip, limit):
            return db.execute(
                "SELECT id,x,y,yaw,jpeg FROM route_frames WHERE site=? AND run=? ORDER BY id DESC LIMIT ?",
                (site, trip, limit),
            ).fetchall()[::-1]

        recent = rows(run, 6)
        if len(recent) < 3:
            return [], {}
        first = db.execute(
            "SELECT min(id) FROM route_frames WHERE site=? AND run=?", (site, run)
        ).fetchone()[0]
        refs = db.execute(
            """SELECT run FROM route_frames WHERE site=? AND run<>?
            AND id<? GROUP BY run HAVING count(*)>=3 ORDER BY max(id) DESC LIMIT 6""",
            (site, run, first),
        ).fetchall()

        def references(trip):
            # Bound descriptors and RGB reads, not the time span of a map.
            data = db.execute(
                "select id,node from route_frames where site=? and run=? order by id",
                (site, trip),
            ).fetchall()
            if len(data) <= 32:
                return rows(trip, 32)
            anchors = [i for i, (_, node) in enumerate(data) if node is not None]
            keep = {0, 1, 2, len(data) - 1, len(data) - 2, len(data) - 3}
            if anchors:
                keep.update(
                    anchors[int(k)]
                    for k in np.linspace(0, len(anchors) - 1, min(14, len(anchors)))
                )
            while len(keep) < 32:
                ordered = sorted(keep)
                a, b = max(zip(ordered, ordered[1:]), key=lambda ab: ab[1] - ab[0])
                keep.add((a + b) // 2)
            ids = [data[k][0] for k in keep]
            return db.execute(
                "select id,x,y,yaw,jpeg from route_frames where site=? and run=? and id in ("
                + ",".join("?" for _ in ids)
                + ") order by id",
                (site, trip, *ids),
            ).fetchall()

        return recent, {trip: references(trip) for (trip,) in refs}

    def save_model(self, site, run, info, index, ply):
        from io import BytesIO

        with np.load(BytesIO(index), allow_pickle=False) as data:
            xyz = data["xyz"]
            pts = xyz[abs(xyz[:, 2]) < 4, :2]
            preview = pts[:: max(1, math.ceil(len(pts) / 1100))].round(2).tolist()
        with self.db:
            if not self.db.execute(
                "select 1 from route_frames where site=? and run=?", (site, run)
            ).fetchone():
                raise ValueError("原路线已不存在")
            previous = self.db.execute(
                "select info from sfm_maps where site=? and run=?", (site, run)
            ).fetchone()
            if (
                previous
                and json.loads(previous[0]).get("environment")
                and not info.get("environment")
            ):
                raise ValueError("本次只生成稀疏图，保留原环境图")
            self.db.execute(
                "insert or replace into sfm_maps values(?,?,?,?,?,?)",
                (
                    site,
                    run,
                    json.dumps(info),
                    index,
                    ply,
                    json.dumps(preview, allow_nan=False),
                ),
            )

    def models(self, site, run):
        return self.db.execute(
            "select run,features from sfm_maps where site=? and run<>? order by rowid desc limit 3",
            (site, run),
        ).fetchall()

    def register(self, site, run, matches, *, replace=False):
        with self.db:
            if replace:
                self.db.execute(
                    "DELETE FROM map_registration WHERE site=? AND run=?", (site, run)
                )
            for trip, (t, pairs) in matches.items():
                self.db.execute(
                    "INSERT OR REPLACE INTO map_registration VALUES(?,?,?,?,?,?,?)",
                    (site, run, trip, t.x, t.y, t.yaw, json.dumps(pairs)),
                )

    def backfill(self):
        # Index legacy named views once. Do not load unrelated run RGB streams.
        rows = self.db.execute("""SELECT site,run,id,node,jpeg FROM (
            SELECT site,run,id,node,jpeg,row_number() OVER(PARTITION BY site,node ORDER BY id DESC) AS rank
            FROM route_frames WHERE node IS NOT NULL AND event IN ('start','place','passage'))
            WHERE rank<=3 AND NOT EXISTS (SELECT 1 FROM map_anchors WHERE frame=id) ORDER BY id""").fetchall()
        for site, run, key, node, jpeg in rows:
            if jpeg:
                self.index(site, run, key, node, jpeg)
        # Upgrade the latest archived map once without rewriting routes or labels.
        for (
            site,
            run,
        ) in self.db.execute("""SELECT site,run FROM route_frames WHERE id IN
                (SELECT max(id) FROM route_frames GROUP BY site)""").fetchall():
            if not self.db.execute(
                "SELECT 1 FROM map_registration WHERE site=? AND run=?", (site, run)
            ).fetchone():
                self.register(
                    site, run, match_sequences(*self.sequences(self.db, site, run))
                )

    def snapshot(self, site, run=None, robot=None, plan=None, kind=""):
        if not run:
            row = self.db.execute(
                "SELECT run FROM route_frames WHERE site=? ORDER BY id DESC LIMIT 1",
                (site,),
            ).fetchone()
            run = row[0] if row else None
        return display(self.db, site, run, robot, plan or [], kind, intersect)

    def candidates(self, site):
        return [
            r[0]
            for r in self.db.execute(
                "SELECT node FROM map_anchors WHERE site=? GROUP BY node ORDER BY max(frame) DESC LIMIT 32",
                (site,),
            )
        ]

    def associate(self, site, run, key, node, jpeg):
        candidates = self.candidates(site)
        if not candidates or node in candidates:
            return
        anchor = self.locate(site, jpeg, candidates)
        if not anchor:
            return
        # Correspondence only. Never merge place IDs or infer an edge.
        row = self.db.execute(
            """SELECT coalesce(m.anchor,a.node) FROM map_anchors a
            LEFT JOIN map_aliases m USING(site,frame)
            WHERE a.site=? AND a.run<>? AND a.node=? ORDER BY a.frame DESC LIMIT 1""",
            (site, run, anchor),
        ).fetchone()
        if row:
            with self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO map_aliases VALUES(?,?,?)",
                    (site, key, row[0]),
                )
            return row[0]

    def note(self, site, run, step, goal, stamp, pose, image_x):
        if (
            not pose
            or not 0 <= image_x <= 1000
            or not all(map(math.isfinite, (pose.x, pose.y, pose.yaw, stamp)))
        ):
            return
        key = (site, run, step, goal)
        with self.db:
            self.db.execute(
                "DELETE FROM map_rays WHERE site=? AND run=? AND step=? AND goal=? AND (x-?)*(x-?)+(y-?)*(y-?)<0.04",
                (*key, pose.x, pose.x, pose.y, pose.y),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO map_rays VALUES(?,?,?,?,?,?,?,?)",
                (*key, stamp, pose.x, pose.y, bearing(pose, image_x)),
            )
            self.db.execute(
                "DELETE FROM map_rays WHERE rowid IN (SELECT rowid FROM map_rays WHERE site=? AND run=? AND step=? AND goal=? ORDER BY stamp DESC LIMIT -1 OFFSET 16)",
                key,
            )

    def hint(self, site, run, step, goal, pose):
        rows = self.db.execute(
            "SELECT x,y,angle FROM map_rays WHERE site=? AND run=? AND step=? AND goal=? ORDER BY stamp DESC",
            (site, run, step, goal),
        ).fetchall()
        source = "local"
        if pose and goal and not intersect(rows):
            # Only pool estimates from unambiguous, registered historical trips.
            groups = {}
            for trip, t in transforms(self.db, site, run).items():
                if trip == run:
                    continue
                for i, name, x, y, a in self.db.execute(
                    """SELECT step,goal,x,y,angle FROM map_rays m WHERE site=? AND run=?
                    AND NOT EXISTS (SELECT 1 FROM navigation_exclusions r
                        WHERE r.site=m.site AND r.run=m.run)
                    ORDER BY stamp DESC""",
                    (site, trip),
                ):
                    if goal_key(name) == goal_key(goal):
                        groups.setdefault((trip, i, name), []).append(t.ray(x, y, a))
            hypotheses = [(hit, rs) for rs in groups.values() if (hit := intersect(rs))]
            if not rows and not hypotheses and len(groups) == 1:
                # One earlier sightline is an observation waypoint, never range.
                rows, source = next(iter(groups.values()))[:1], "aligned"
            if not hypotheses and rows and source == "local":
                # Separate trips may each have only one useful line of sight.
                pooled = list(rows)
                for rs in groups.values():
                    for ray in rs:
                        if len(pooled) < 16 and all(
                            math.dist(ray[:2], other[:2]) >= 0.45 for other in pooled
                        ):
                            pooled.append(ray)
                joint = intersect(pooled)
                if joint and joint[1] == len(pooled):
                    rows, source = pooled, "aligned"
            if hypotheses:
                (xy, _), past = max(hypotheses, key=lambda item: item[0][1])
                if all(math.dist(xy, hit[0]) <= 0.8 for hit, _ in hypotheses):
                    # Current observation must agree, even if historical votes dominate.
                    if all(
                        abs(wrap(math.atan2(xy[1] - y, xy[0] - x) - a)) <= 0.22
                        for x, y, a in rows
                    ):
                        rows = rows + past[: max(0, 16 - len(rows))]
                        source = "aligned"
        if not rows or not pose:
            return
        x, y, angle = min(rows, key=lambda r: math.hypot(r[0] - pose.x, r[1] - pose.y))
        result = dict(observer=[x, y], observations=len(rows), source=source)
        estimate = intersect(rows)
        if estimate:
            (tx, ty), n = estimate
            result.update(xy=[tx, ty], inliers=n)
            if math.hypot(tx - pose.x, ty - pose.y) < 0.4:
                return result
            angle = math.atan2(ty - pose.y, tx - pose.x)
        elif math.hypot(x - pose.x, y - pose.y) > 0.65:
            return result
        result["bearing_deg"] = round(math.degrees(wrap(angle - pose.yaw)))
        return result

    def next_viewpoint(self, site, run, pose, observer, references):
        """Dijkstra over measured, directed links in a registered frame."""
        origin = (pose.x, pose.y)
        if not references or math.dist(origin, observer) < 0.75:
            return
        graph = nx.DiGraph()
        for ref, t in transforms(self.db, site, run).items():
            if ref not in references:
                continue
            coords = {
                k: t.point(x, y)
                for k, x, y in self.db.execute(
                    "select id,x,y from route_frames where site=? and run=?",
                    (site, ref),
                )
            }
            edges = self.db.execute(
                """select f.frames from usable_passages p join passage_frames f
                using(site,run,first,last) where p.site=? and p.run=? and not exists
                (select 1 from blocked b where b.site=p.site and b.a=p.a and b.b=p.b)""",
                (site, ref),
            )
            for (encoded,) in edges:
                ids = json.loads(encoded)
                for a, b in zip(ids, ids[1:]):
                    if a in coords and b in coords:
                        length = math.dist(coords[a], coords[b])
                        if length <= 1.4:
                            graph.add_edge(a, b, weight=length)
            for k in graph:
                if k in coords:
                    graph.nodes[k]["xy"] = coords[k]
        if not graph:
            return

        def nearest(point, radius):
            k = min(graph, key=lambda n: math.dist(point, graph.nodes[n]["xy"]))
            if math.dist(point, graph.nodes[k]["xy"]) <= radius:
                return k

        a, b = nearest(origin, 0.35), nearest(observer, 0.4)
        if a is None or b is None or not nx.has_path(graph, a, b):
            return
        path = nx.dijkstra_path(graph, a, b)
        for key in path[1:]:
            xy = graph.nodes[key]["xy"]
            if math.dist(origin, xy) > 1.4:
                return
            if math.dist(origin, xy) >= 0.55:
                return key, xy

    def index(self, site, run, key, node, jpeg):
        data = features(jpeg)
        if data is None:
            return
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO map_anchors VALUES(?,?,?,?,?,?)",
                (site, run, key, node, *(v.tobytes() for v in data)),
            )
            self.db.execute(
                "DELETE FROM map_anchors WHERE rowid IN (SELECT rowid FROM map_anchors WHERE site=? AND node=? ORDER BY frame DESC LIMIT -1 OFFSET 3)",
                (site, node),
            )

    def locate(self, site, jpeg, candidates):
        scores = {}
        query = None
        for node in list(dict.fromkeys(candidates))[:36]:
            for coords, desc in self.db.execute(
                "SELECT coords,descriptors FROM map_anchors WHERE site=? AND node=? ORDER BY frame DESC LIMIT 2",
                (site, node),
            ):
                if query is None:
                    query = features(jpeg)
                    if query is None:
                        return
                n = score(
                    query,
                    np.frombuffer(coords, np.float32).reshape(-1, 2),
                    np.frombuffer(desc, np.uint8).reshape(-1, 32),
                )
                if n:
                    scores[node] = max(n, scores.get(node, 0))
        best = sorted(scores, key=scores.get, reverse=True)
        # Avoid suppressing relocalization on sparse overlap, or when two
        # distinct nodes independently have substantial geometric support.
        minimum = FEATURES // 10
        if not best or scores[best[0]] < minimum:
            return None
        if len(best) > 1 and (
            (scores[best[1]] >= minimum and scores[best[0]] < 3 * minimum)
            or 2 * scores[best[1]] >= scores[best[0]]
        ):
            return None
        return best[0]

    def closed(self, site, nodes):
        blocked = set(self.db.execute("SELECT a,b FROM blocked WHERE site=?", (site,)))
        return any(edge in blocked for edge in zip(nodes, nodes[1:]))

    def registered_return(self, site, run, path, text):
        """Find shorter directed paths over registered, verified passages.

        Never join by proximity alone. Both endpoints must correspond by
        identity and geometry. Only real adjacent frame IDs join the edges.
        """
        from trail import Mark, Pose

        if len(path) < 2 or retrace(text) or not path[0].node or not path[-1].node:
            return
        if self.closed(site, [path[0].node, path[-1].node]):
            return
        aliases = dict(
            self.db.execute(
                "select frame,anchor from map_aliases where site=?", (site,)
            )
        )
        first, last = (aliases.get(m.id, m.node) for m in (path[0], path[-1]))
        if first == last or path[0].pose.distance(path[-1].pose) < 1.2:
            return
        graph = nx.DiGraph()
        marks = {}
        stations = {}
        edges = set()
        cost = path_length(path)
        priors = experience.route_priors(self.db, site, run)
        for ref, t in transforms(self.db, site, run).items():
            if ref == run or not history_evidence(self.db, site, ref):
                continue
            local = {
                k: Mark(k, Pose(*t.ray(x, y, yaw)), n)
                for k, x, y, yaw, n in self.db.execute(
                    "select id,x,y,yaw,node from route_frames where site=? and run=?",
                    (site, ref),
                )
            }
            marks.update(local)
            for encoded, destination, origin, length in self.db.execute(
                """select f.frames,p.b,p.a,p.distance from usable_passages p join passage_frames f using(site,run,first,last)
                where p.site=? and p.run=? and not exists
                (select 1 from blocked b where b.site=p.site and b.a=p.a and b.b=p.b)""",
                (site, ref),
            ):
                if not history_evidence(self.db, site, ref, destination):
                    continue
                keys = json.loads(encoded)
                if len(keys) < 2 or any(k not in local for k in keys):
                    continue
                edge = aliases.get(keys[0], origin), aliases.get(keys[-1], destination)
                factor = experience.edge_factor(priors, edge, length) if length else 1.0
                for a, b in zip(keys, keys[1:]):
                    d = marks[a].pose.distance(marks[b].pose)
                    if d <= 1.35 and a < b:
                        graph.add_edge(a, b, weight=d * factor)

            for k in local:
                if k not in graph:
                    continue
                place = aliases.get(k, marks[k].node)
                if place:
                    stations.setdefault(place, {}).setdefault(ref, []).append(k)

        # A transfer must agree on both an independent anchor and its metric position.
        # A non-unique station within a trip is not a bridge.
        for place, trips in stations.items():
            if place in (first, last):
                continue
            for a, b in combinations(
                [ks[0] for ks in trips.values() if len(ks) == 1], 2
            ):
                gap = marks[a].pose.distance(marks[b].pose)
                if gap <= 0.25:
                    for src, dst in [(a, b), (b, a)]:
                        edges.add((src, dst))
                        graph.add_edge(src, dst, weight=gap + 0.35)

        def endpoints(place, pose):
            for ks in stations.get(place, {}).values():
                close = [k for k in ks if marks[k].pose.distance(pose) <= 0.30]
                if len(close) == 1:
                    yield close[0]

        starts = list(endpoints(first, path[0].pose))
        ends = list(endpoints(last, path[-1].pose))
        if not starts or not ends:
            return
        lengths, paths = nx.multi_source_dijkstra(graph, starts, cutoff=cost)
        for end in sorted(ends, key=lambda k: lengths.get(k, math.inf)):
            ids = paths.get(end, [])
            if len(ids) < 3:
                continue
            candidate = [
                path[0],
                *(
                    marks[k]
                    for prev, k in zip(ids, ids[1:-1])
                    if (prev, k) not in edges
                ),
                path[-1],
            ]
            if any(
                a.pose.distance(b.pose) > 1.35 for a, b in zip(candidate, candidate[1:])
            ):
                continue
            if self.closed(site, [m.node for m in candidate if m.node]) or self.closed(
                site, [aliases.get(m.id, m.node) for m in candidate if m.node]
            ):
                continue
            if path_length(candidate) < cost:
                return candidate

    def return_path(
        self, site, start, dest, text, original_length, *, run="", trace=None
    ):
        if not start or not dest or start == dest or retrace(text):
            return
        graph = nx.DiGraph()
        priors = experience.route_priors(self.db, site, run)
        for a, b, d, turns in self.db.execute(
            """SELECT a,b,distance,corners FROM usable_passages p WHERE site=?
            AND NOT EXISTS (SELECT 1 FROM blocked t WHERE t.site=p.site AND t.a=p.a AND t.b=p.b)
            ORDER BY last DESC""",
            (site,),
        ):
            if not graph.has_edge(a, b) and d > 0:
                units = d + 0.35 * len(json.loads(turns))
                factor = experience.edge_factor(priors, (a, b), d)
                graph.add_edge(a, b, weight=units * factor, measured=units)
                if factor != 1.0 and trace is not None:
                    trace.append(dict(a=a, b=b, **priors[a, b]))
        if start in graph and dest in graph and nx.has_path(graph, start, dest):
            path = nx.dijkstra_path(graph, start, dest, weight="weight")
            if nx.path_weight(graph, path, "measured") < original_length:
                return path[1:]
            # Learning must never hide a real shortcut or make a longer path shorter.
            if priors:
                length, path = nx.single_source_dijkstra(
                    graph, start, dest, weight="measured"
                )
                if length < original_length:
                    return path[1:]
