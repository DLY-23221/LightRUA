"""Site-scoped semantic evidence. All geometry retains its source odometry frame."""

import json
import math
from atlas import Transform, transforms
from spatial import intersect


def semantic_frames(db, site, run):
    """At most one shared map. Never add this indirect evidence to a costmap."""
    direct = transforms(db, site, run)
    alternatives = {}
    for trip, ref, x, y, yaw, raw in db.execute(
        "select run,reference,x,y,yaw,pairs from map_registration where site=?", (site,)
    ):
        if ref not in direct or trip in direct or len(json.loads(raw)) < 3:
            continue
        base = direct[ref]
        tx, ty = Transform(yaw=-yaw).point(-x, -y)
        transform = Transform(*base.point(tx, ty), base.yaw - yaw)
        alternatives.setdefault(trip, []).append(transform)
    for trip, options in alternatives.items():
        t = options[0]
        if all(
            math.hypot(t.x - u.x, t.y - u.y) <= 0.35
            and abs(math.remainder(t.yaw - u.yaw, math.tau)) <= 0.1
            for u in options
        ):
            direct[trip] = t
    return direct


def sensitivity(point, origins):
    """Major axis of linearized bearing error using intersect's angular tolerance.
    This ignores odometry drift. It is not a calibrated confidence interval.
    """
    xx = yy = xy = 0.0
    for x, y in origins:
        dx, dy = point[0] - x, point[1] - y
        d2 = dx * dx + dy * dy
        if d2 < 0.15:
            continue
        xx += (dy / d2) ** 2
        yy += (dx / d2) ** 2
        xy -= dx * dy / d2**2
    least = (xx + yy - math.hypot(xx - yy, 2 * xy)) / 2
    return round(0.105 / math.sqrt(least), 2) if least > 1e-9 else None


class SiteStore:
    def __init__(self, db):
        self.db = db
        db.executescript("""
        CREATE TABLE IF NOT EXISTS object_visits(
            site TEXT,run TEXT,step INTEGER,object_id TEXT,alias TEXT,node INTEGER,
            position TEXT,observer TEXT,approach TEXT,support INTEGER,seen TEXT,
            PRIMARY KEY(site,run,step));
        CREATE INDEX IF NOT EXISTS instance_history ON object_visits(site,object_id);
        CREATE VIEW IF NOT EXISTS trusted_visits AS
            SELECT v.rowid AS visit_id, v.* FROM object_visits v
            WHERE NOT EXISTS (SELECT 1 FROM rejected_visits r
                WHERE r.site=v.site AND r.run=v.run AND r.step=v.step);
        CREATE VIEW IF NOT EXISTS named_places AS
            SELECT p.id,p.site,CASE WHEN EXISTS (
                SELECT 1 FROM rejected_visits r WHERE r.site=p.site AND r.node=p.id)
                AND NOT EXISTS (SELECT 1 FROM trusted_visits t WHERE t.site=p.site AND t.node=p.id)
                THEN '未绑定地标' ELSE p.name END AS name FROM places p;
        CREATE TABLE IF NOT EXISTS site_experience(
            site TEXT,run TEXT,step INTEGER,kind TEXT,detail TEXT,at TEXT,
            PRIMARY KEY(site,run,step,kind,at));
        """)
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS site_revisions(site TEXT PRIMARY KEY, revision INTEGER NOT NULL)"
            )
            db.execute(
                "INSERT OR IGNORE INTO site_revisions SELECT site,count(*) FROM route_frames GROUP BY site"
            )
            for table in (
                "route_frames",
                "map_registration",
                "map_rays",
                "map_aliases",
                "sfm_maps",
                "passages",
                "blocked",
                "assessments",
                "rejected_visits",
                "map_anchors",
            ):
                for op in ("INSERT", "UPDATE", "DELETE"):
                    row = "OLD" if op == "DELETE" else "NEW"
                    db.execute(f"""CREATE TRIGGER IF NOT EXISTS revision_{table}_{op} AFTER {op} ON {table}
                        BEGIN
                          INSERT INTO site_revisions(site,revision) VALUES({row}.site,1)
                          ON CONFLICT(site) DO UPDATE SET revision=revision+1;
                        END""")
            db.execute("""INSERT OR IGNORE INTO site_experience
                SELECT site,run,coalesce(json_extract(data,'$.step'),0),json_extract(data,'$.kind'),data,
                  coalesce(json_extract(data,'$.at'),'')
                FROM run_events WHERE json_extract(data,'$.kind') in
                  ('finish','replan','route_failure','replan_retry','verified')""")
        # Recover legacy verified go steps. Exclude return/turn events without positive evidence.
        with db:
            for site, run, data in db.execute("""SELECT site,run,data FROM run_events e
                WHERE json_extract(data,'$.kind')='verified' AND NOT EXISTS (
                  SELECT 1 FROM object_visits v WHERE v.site=e.site AND v.run=e.run
                  AND v.step=json_extract(e.data,'$.step')) ORDER BY id""").fetchall():
                self.ingest(site, run, json.loads(data))

    def ingest(self, site, run, event):
        kind = event.get("kind")
        step = event.get("step", 0)
        if kind in ("replan", "finish", "route_failure", "verified", "replan_retry"):
            self.db.execute(
                "INSERT OR REPLACE INTO site_experience VALUES(?,?,?,?,?,?)",
                (
                    site,
                    run,
                    step,
                    kind,
                    json.dumps(event, ensure_ascii=False),
                    event.get("at", ""),
                ),
            )
        if kind != "verified" or not event.get("node") or not event.get("goal"):
            return
        from planner import target_key
        from navigation import landmark_goal

        label = landmark_goal(event["goal"])
        node = event["node"]
        rays = self.db.execute(
            """SELECT x,y,angle FROM map_rays WHERE site=? AND run=? AND step=? AND goal=? ORDER BY stamp DESC LIMIT 24""",
            (site, run, step, label),
        ).fetchall()
        if event.get("task_kind") != "go" and (event.get("task_kind") or not rays):
            if event.get("task_kind") != "revisit":
                return
            hit = self.db.execute(
                "SELECT DISTINCT object_id,alias FROM trusted_visits WHERE site=? AND node=?",
                (site, node),
            ).fetchall()
            if len(hit) != 1:
                return
            label = hit[0][1]
        est = intersect(rays)
        position, support = est if est else (None, 0)
        if position:

            def supports(row):
                x, y, a = row
                dx, dy = position[0] - x, position[1] - y
                along = dx * math.cos(a) + dy * math.sin(a)
                return (
                    0.39 <= along <= 15.01
                    and abs(dx * math.sin(a) - dy * math.cos(a)) < along * 0.105 + 0.01
                )

            rays = [r for r in rays if supports(r)]
        approach = self.db.execute(
            "SELECT x,y FROM route_frames WHERE site=? AND run=? AND node=? AND event='place' ORDER BY id DESC LIMIT 1",
            (site, run, node),
        ).fetchone()
        frames = semantic_frames(self.db, site, run)
        hits = set()
        incompatible = set()
        key = target_key(label)
        for oid, trip, name, other, raw in self.db.execute(
            "SELECT object_id,run,alias,node,position FROM trusted_visits WHERE site=?",
            (site,),
        ):
            if key != target_key(name):
                continue
            xy = json.loads(raw)
            if trip in frames and position and xy:
                if math.dist(frames[trip].point(*xy), position) <= 0.65:
                    hits.add(oid)
                else:
                    incompatible.add(oid)
            elif node == other:
                hits.add(oid)
        hits -= incompatible
        oid = next(iter(hits)) if len(hits) == 1 else f"obj_{run}_{step}"
        self.db.execute(
            "INSERT OR IGNORE INTO object_visits VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                site,
                run,
                step,
                oid,
                label,
                node,
                json.dumps(position),
                json.dumps([r[:2] for r in rays]),
                json.dumps(approach),
                support,
                event.get("at", ""),
            ),
        )

    def reject_visit(self, site, run, step, node, reason):
        """Quarantine only the semantic binding. Preserve the route and raw observations."""
        with self.db:
            inserted = self.db.execute(
                """INSERT OR REPLACE INTO rejected_visits(site,run,step,node,reason)
                SELECT site,run,step,node,? FROM object_visits
                WHERE site=? AND run=? AND step=? AND node=?""",
                (reason, site, run, step, node),
            )
            if inserted.rowcount != 1:
                raise ValueError("没有匹配的到访记录")

    def summary(self, site):
        result = {}
        flagged = {
            r
            for (r,) in self.db.execute(
                """SELECT run FROM assessments WHERE site=?
          AND (json_extract(data,'$.collision')=1 OR json_extract(data,'$.interventions')>0)""",
                (site,),
            )
        }
        version = 0
        for (
            version,
            oid,
            alias,
            node,
            trip,
            point,
            obs,
            park,
            support,
            seen,
        ) in self.db.execute(
            """SELECT visit_id,object_id,alias,node,run,position,observer,approach,support,seen FROM trusted_visits WHERE site=? ORDER BY visit_id""",
            (site,),
        ):
            item = result.setdefault(
                oid, dict(id=oid, aliases=[], visits=0, nodes=[], position=None)
            )
            if alias not in item["aliases"]:
                item["aliases"].append(alias)
            if node not in item["nodes"]:
                item["nodes"].append(node)
            item["visits"] += 1
            item.update(
                approach=node,
                approach_xy=json.loads(park),
                frame=trip,
                last_observed=seen,
            )
            if json.loads(obs):
                item.update(observers=json.loads(obs), observer_frame=trip)
            if support:
                item.update(
                    position=json.loads(point),
                    position_frame=trip,
                    sensitivity_m=sensitivity(json.loads(point), json.loads(obs)),
                    inliers=support,
                    uncertainty="双视角估计" if support == 2 else "多视角估计",
                )
            item["review_flag"] = any(
                item.get(k) in flagged
                for k in ("position_frame", "observer_frame", "frame")
            )
        counts = dict(
            self.db.execute(
                """SELECT kind,count(*) FROM site_experience e WHERE site=?
                   AND (kind!='verified' OR NOT EXISTS (
                       SELECT 1 FROM rejected_visits r WHERE r.site=e.site
                       AND r.run=e.run AND r.step=e.step))
                   GROUP BY kind""",
                (site,),
            )
        )
        revision = self.db.execute(
            "SELECT revision FROM site_revisions WHERE site=?", (site,)
        ).fetchone()
        return dict(
            version=version,
            map_version=revision[0] if revision else 0,
            objects=list(result.values()),
            experience=dict(
                runs=counts.get("finish", 0),
                replans=counts.get("replan", 0),
                verified=counts.get("verified", 0),
            ),
        )

    def lookup(self, site, text):
        from planner import unique_target

        objects = self.summary(site)["objects"]
        key = unique_target(
            text, [(alias, v["id"]) for v in objects for alias in v["aliases"]]
        )
        return next((v for v in objects if v["id"] == key), None)

    def hint(self, site, run, text, pose):
        # Reject ambiguous identities before filtering by registration or operator labels.
        obj = self.lookup(site, text)
        if (
            not obj
            or obj["review_flag"]
            or not obj.get("observers")
            or not obj.get("position")
            or obj.get("observer_frame") != obj.get("position_frame")
        ):
            return
        frames = semantic_frames(self.db, site, run)
        t = frames.get(obj["position_frame"])
        view = frames.get(obj["observer_frame"])
        if not t or not view:
            return
        point = t.point(*obj["position"])
        observer = min(
            (view.point(*p) for p in obj["observers"]),
            key=lambda p: math.dist(p, (pose.x, pose.y)),
        )
        result = dict(
            xy=point,
            inliers=obj["inliers"],
            observer=observer,
            observations=len(obj["observers"]),
            source="aligned",
            object_id=obj["id"],
        )
        if math.dist(point, (pose.x, pose.y)) >= 0.4:
            from odometry import wrap

            result["bearing_deg"] = round(
                math.degrees(
                    wrap(math.atan2(point[1] - pose.y, point[0] - pose.x) - pose.yaw)
                )
            )
        return result
