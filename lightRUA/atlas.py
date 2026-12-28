"""Align local odometry frames only when independent shared places agree."""

import json
import math

import intent
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations


def goal_key(text):
    text = re.sub(r"\s+", "", text).casefold().strip("。，.")
    text = re.sub(
        r"^(?:请)?(?:前往|走到|移动到|到达|去找|找到|寻找|去往|去)(?:[左右正]?前方的?)?",
        "",
        text,
    )
    return intent.destination(text)


@dataclass(frozen=True)
class Transform:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def point(self, x, y):
        a, b = math.cos(self.yaw), math.sin(self.yaw)
        return [self.x + a * x - b * y, self.y + b * x + a * y]

    def ray(self, x, y, angle):
        return (*self.point(x, y), angle + self.yaw)


def fit(pairs):
    # Reject insufficient baseline, inconsistent distances and ambiguous matches.
    if len(pairs) < 2:
        return
    options = []
    for (p, q), (r, s) in combinations(pairs, 2):
        a, b = math.dist(p, r), math.dist(q, s)
        if min(a, b) < 1.2 or abs(a - b) > min(0.6, 0.15 * max(a, b)):
            continue
        theta = math.atan2(s[1] - q[1], s[0] - q[0]) - math.atan2(
            r[1] - p[1], r[0] - p[0]
        )
        u, v = Transform(yaw=theta).point(*p)
        t = Transform(q[0] - u, q[1] - v, theta)
        errors = [math.dist(t.point(*src), dst) for src, dst in pairs]
        n = sum(e <= 0.45 for e in errors)
        if n * 2 > len(pairs):
            options.append((n, sum(min(e, 1) for e in errors), t))
    if not options:
        return
    n, _, best = min(options, key=lambda item: (-item[0], item[1]))
    for count, _, alt in options:
        if count == n and any(
            math.dist(best.point(*p), alt.point(*p)) > 0.65 for p, _ in pairs
        ):
            return
    # Least-squares SE(2) on the consensus only. Keep scale fixed.
    agreed = [(a, b) for a, b in pairs if math.dist(best.point(*a), b) <= 0.45]
    if len(agreed) >= 3:
        (x, y), (u, v) = [
            tuple(sum(axis) / len(agreed) for axis in zip(*points))
            for points in zip(*agreed)
        ]
        dot = cross = 0.0
        for (px, py), (qx, qy) in agreed:
            dot += (px - x) * (qx - u) + (py - y) * (qy - v)
            cross += (px - x) * (qy - v) - (py - y) * (qx - u)
        if math.hypot(dot, cross) > 1e-8:
            angle = math.atan2(cross, dot)
            a, b = Transform(yaw=angle).point(x, y)
            refined = Transform(u - a, v - b, angle)
            if all(math.dist(refined.point(*p), q) <= 0.45 for p, q in agreed):
                return refined
    return best


def transforms(db, site, run):
    locations = defaultdict(dict)
    for trip, n, x, y in db.execute(
        """SELECT f.run,coalesce(a.anchor,f.node),f.x,f.y
        FROM route_frames f LEFT JOIN map_aliases a ON a.site=f.site AND a.frame=f.id
        WHERE f.site=? AND f.node IS NOT NULL AND f.event IN ('start','place','passage')
        ORDER BY f.id""",
        (site,),
    ):
        nodes = locations[trip]
        if n not in nodes:
            nodes[n] = (x, y)
        elif nodes[n] and math.dist(nodes[n], (x, y)) > 0.65:
            nodes[n] = None
    base = locations[run]
    result = {run: Transform()}
    for trip, other in locations.items():
        if trip == run:
            continue
        pairs = [(p, base[n]) for n, p in other.items() if p and base.get(n)]
        t = fit(pairs)
        if t:
            result[trip] = t
    for trip, x, y, yaw in db.execute(
        "SELECT reference,x,y,yaw FROM map_registration WHERE site=? AND run=?",
        (site, run),
    ):
        if trip not in result:
            result[trip] = Transform(x, y, yaw)
    return result


def display(db, site, run, robot, plan, plan_kind, intersect):
    result = dict(
        site=site,
        run=run,
        robot=robot,
        plan=plan,
        plan_kind=plan_kind,
        track=[],
        nodes=[],
        paths=[],
        targets=[],
        aligned=0,
    )
    if not run:
        return result
    frames = transforms(db, site, run)
    result["aligned"] = len(frames) - 1
    result["clouds"] = []
    for ref, info, preview in db.execute(
        "select run,info,preview from sfm_maps where site=? order by (run=?) desc, rowid desc",
        (site, run),
    ):
        if ref in frames:
            pts = [frames[ref].point(*pair) for pair in json.loads(preview)]
            result["clouds"].append(
                dict(
                    run=ref,
                    info=json.loads(info),
                    points=pts,
                    transform=vars(frames[ref]),
                )
            )
            if len(result["clouds"]) >= 3:
                break
    names = dict(db.execute("SELECT id,name FROM named_places WHERE site=?", (site,)))
    nodes = {}
    for trip, t in frames.items():
        points = {}
        for key, x, y, node in db.execute(
            "SELECT id,x,y,node FROM route_frames WHERE site=? AND run=? ORDER BY id",
            (site, trip),
        ):
            p = t.point(x, y)
            points[key] = p
            if node:
                nodes.setdefault(
                    node,
                    dict(id=node, xy=p, name=names.get(node, ""), history=trip != run),
                )
            if trip == run:
                result["track"].append(p)
        for a, b, ids in db.execute(
            """SELECT p.a,p.b,f.frames FROM usable_passages p JOIN passage_frames f
        USING(site,run,first,last) WHERE p.site=? AND p.run=? AND NOT EXISTS
        (SELECT 1 FROM blocked b WHERE b.site=p.site AND b.a=p.a AND b.b=p.b)""",
            (site, trip),
        ):
            keys = json.loads(ids)
            if len(keys) >= 2 and all(i in points for i in keys):
                result["paths"].append(dict(a=a, b=b, points=[points[i] for i in keys]))
        groups = defaultdict(list)
        for step, goal, x, y, angle in db.execute(
            """SELECT step,goal,x,y,angle FROM map_rays m WHERE site=? AND run=?
            AND NOT EXISTS (SELECT 1 FROM rejected_visits r
                WHERE r.site=m.site AND r.run=m.run AND r.step=m.step)
            ORDER BY stamp DESC""",
            (site, trip),
        ):
            groups[step, goal].append(t.ray(x, y, angle))
        for (step, goal), rows in groups.items():
            estimate = intersect(rows)
            result["targets"].append(
                dict(
                    goal=goal,
                    step=step,
                    history=trip != run,
                    xy=estimate[0] if estimate else None,
                    ray=rows[0],
                    count=len(rows),
                    inliers=estimate[1] if estimate else 0,
                )
            )
    result["nodes"] = list(nodes.values())
    return result
