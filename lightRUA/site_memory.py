"""Site-scoped semantic evidence. All geometry retains its source odometry frame."""

import json
import math
import re
from atlas import Transform, transforms
from spatial import intersect


def _instance_name(key):
    """Allow optional relation particles while keeping anchor, side and attributes."""
    return re.sub(r"(旁|[左右]侧)的?", r"\1", key.replace("旁边", "旁"))


def _view_name(key):
    """Normalize wording only for choosing where to look, never for binding."""
    key = re.sub(r"([红橙黄绿蓝紫白黑灰棕])色的?", r"\1", key.removeprefix("到"))
    key = re.sub(r"大门(?=旁|左侧|右侧)", "门", key)
    return _instance_name(key)


def _less_specific(short, long):
    # Accept an unqualified noun at a relation boundary, but not another anchor.
    # In descriptions like 图书展台的图书 the same noun can occur twice.
    anchor, _, noun = long.partition("的")
    head = re.split(r"[的旁侧]", long)[-1]
    return (
        head == short
        or (
            len(head) == len(short) + 1
            and head[0] in "红橙黄绿蓝紫白黑灰棕"
            and head[1:] == short
        )
        or (anchor == short and len(noun) >= 2 and noun in anchor)
    )


def _valid_xy(point):
    return (
        isinstance(point, list)
        and len(point) == 2
        and all(type(v) in (int, float) and math.isfinite(v) for v in point)
    )


def _view_cue(angles):
    mean = math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles)))
    return dict(
        source="registered_view",
        bearing_deg=round(math.degrees(mean), 2),
        observations=len(angles),
    )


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
    @classmethod
    def reader(cls, db):
        """Query an existing schema without running migrations."""
        obj = cls.__new__(cls)
        obj.db = db
        return obj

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
                "object_visits",
                "demos",
                "passage_frames",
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
                  ('finish','replan','route_failure','replan_retry','verified','recovery_evidence','teleop','collision','takeover','feedback_fault','stop_fault','link_down','exception')""")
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
        if kind == "verified":
            # Places.append_events serializes this same event after ingest, in
            # this transaction. Both journals must report the actual visit.
            event.pop("memory_id", None)
            if event.get("node") and event.get("goal"):
                self._ingest_visit(site, run, step, event)
        if kind in (
            "replan",
            "finish",
            "route_failure",
            "verified",
            "replan_retry",
            "recovery_evidence",
            "teleop",
            "collision",
            "takeover",
            "feedback_fault",
            "stop_fault",
            "link_down",
            "exception",
        ):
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

    def _ingest_visit(self, site, run, step, event):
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
                "SELECT object_id,alias FROM trusted_visits WHERE site=? AND node=? ORDER BY visit_id DESC",
                (site, node),
            ).fetchall()
            if len({oid for oid, _ in hit}) != 1:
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
        key = _instance_name(target_key(label))
        for oid, trip, name, other, raw in self.db.execute(
            "SELECT object_id,run,alias,node,position FROM trusted_visits WHERE site=?",
            (site,),
        ):
            if key != _instance_name(target_key(name)):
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
        stored = self.verified_id(site, run, node, step=step)
        if stored:
            event["memory_id"] = stored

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
                """SELECT run FROM navigation_exclusions WHERE site=?""",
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

    def related(self, site, run, target):
        """Read-only context for language resolution, never a spatial binding."""
        from planner import target_key

        if len(target) < 2:
            return []
        rows = self.db.execute(
            """SELECT v.object_id,v.alias FROM trusted_visits v
            WHERE v.site=? AND v.run<>?
              AND NOT EXISTS (SELECT 1 FROM navigation_exclusions x WHERE x.site=v.site AND x.run=v.run)
            ORDER BY v.visit_id DESC""",
            (site, run),
        )
        result = {}
        for oid, alias in rows:
            if target_key(alias).endswith(target):
                result.setdefault(oid, dict(id=oid, alias=alias[:80]))
                if len(result) >= 3:
                    break
        return list(result.values())

    def recent(self, site, text, *, before=None, exclude_run=""):
        """Resolve time before name. A failed request with no visit is not an arrival."""
        from intent import recent_target
        from planner import target_key

        ref = recent_target(text)
        if not ref:
            return

        def normalize(label):
            return re.sub(
                r"旁边|旁侧",
                "旁",
                target_key(label).replace("的", "").replace("白色大门", "白门"),
            )

        wanted = normalize(ref[1])
        if len(wanted) < 2:
            return

        # Preserve supplied modifiers. Only the archive can carry extra colour detail.
        def fits(label):
            value = normalize(label)
            return value.endswith(wanted) or (
                not re.search("[红橙黄绿蓝紫白黑灰棕]色", wanted)
                and re.sub(
                    r"[红橙黄绿蓝紫白黑灰棕]色(?=[^旁侧]+$)", "", value
                ).endswith(wanted)
            )

        hits = {}
        scoped = None
        for run, oid, alias, node in self.db.execute(
            """SELECT v.run,v.object_id,v.alias,v.node FROM trusted_visits v
            WHERE v.site=? AND v.run <> ? AND (? IS NULL OR (v.seen <> '' AND v.seen < ?))
            AND NOT EXISTS (SELECT 1 FROM navigation_exclusions x
            WHERE x.site=v.site AND x.run=v.run)
            ORDER BY v.seen DESC, v.visit_id DESC""",
            (site, exclude_run, before, before),
        ):
            if scoped and scoped != run:
                break
            if ref[0] in ("上个任务", "上一次任务", "上一趟"):
                scoped = run
            if fits(alias):
                scoped = run
                hits.setdefault(
                    oid, dict(id=oid, approach=node, frame=run, alias=alias)
                )
        if len(hits) == 1:
            return next(iter(hits.values()))

    def lookup(self, site, text):
        """Match the full designation before optional historical colour detail."""
        from planner import target_key

        key = _instance_name(target_key(text))
        if len(key) < 2:
            return
        exact, colour = {}, {}
        for obj in self.summary(site)["objects"]:
            for alias in obj["aliases"]:
                name = _instance_name(target_key(alias))
                if name == key:
                    exact[obj["id"]] = obj
                elif re.sub(r"^[红橙黄绿蓝紫白黑灰棕]色的?", "", name) == key:
                    colour[obj["id"]] = obj
        hits = exact or colour
        if len(hits) == 1:
            return next(iter(hits.values()))

    def verified_id(self, site, run, node, *, step=None):
        """Read the unique ID actually stored for this visit, not a predicted ID."""
        rows = self.db.execute(
            """SELECT DISTINCT object_id FROM trusted_visits
            WHERE site=? AND run=? AND node=? AND (? IS NULL OR step=?) LIMIT 2""",
            (site, run, node, step, step),
        ).fetchall()
        if len(rows) == 1 and rows[0][0]:
            return rows[0][0]

    def _registered_visits(self, site, run):
        """Latest first. No transitive registrations, demonstrations or rejected runs."""
        from planner import target_key

        for ref, x, y, yaw, label, raw, observers in self.db.execute(
            """SELECT r.reference,r.x,r.y,r.yaw,v.alias,v.approach,v.observer
            FROM map_registration r JOIN trusted_visits v
            ON v.site=r.site AND v.run=r.reference
            WHERE r.site=? AND r.run=? AND r.reference<>r.run
            AND CASE WHEN json_valid(r.pairs) THEN json_array_length(r.pairs)>=3 ELSE 0 END
            AND NOT EXISTS (SELECT 1 FROM navigation_exclusions x
              WHERE x.site=v.site AND x.run=v.run)
            AND NOT EXISTS (SELECT 1 FROM assessments a WHERE a.site=v.site
              AND a.run=v.run AND json_extract(a.data,'$.exclude_learning')=1)
            ORDER BY v.visit_id DESC""",
            (site, run),
        ):
            if not label or not all(
                isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, yaw)
            ):
                continue
            try:
                point = json.loads(raw) if raw else None
                if point is not None and not _valid_xy(point):
                    continue
                parked = point is not None
                if not parked:
                    views = json.loads(observers) if observers else []
                    if not isinstance(views, list):
                        continue
                    # Ingest stores ray origins in reverse timestamp order.
                    point = next((p for p in views if _valid_xy(p)), None)
            except (ValueError, TypeError, OverflowError):
                continue
            if point is not None:
                yield ref, target_key(label), Transform(x, y, yaw).point(*point), parked

    def registered_direction(self, site, run, text, pose):
        """Consensus of directly registered visits. Only for selecting a view."""
        from planner import target_key

        key = target_key(text)
        if not key or not pose or not math.isfinite(pose.yaw):
            return
        angles = {}
        for ref, alias, (a, b), parked in self._registered_visits(site, run):
            # Allow an older unqualified noun phrase only at a relation boundary.
            if (
                not parked
                or not alias
                or not (
                    key == alias
                    or key.endswith(("的" + alias, "旁" + alias, "侧" + alias))
                )
            ):
                continue
            dx, dy = a - pose.x, b - pose.y
            if not math.isfinite(dx + dy) or math.hypot(dx, dy) < 0.7:
                return
            angle = math.remainder(math.atan2(dy, dx) - pose.yaw, math.tau)
            if any(
                abs(math.remainder(angle - prev, math.tau)) > math.radians(25)
                for prev in angles.values()
            ):
                return
            angles.setdefault(ref, angle)
        if len(angles) >= 2:
            return _view_cue(angles.values())

    def view_candidates(self, site, run, text, pose):
        """Rank distinct scan bearings. No object identity, range, route or arrival."""
        from planner import target_key

        if (
            not pose
            or not text
            or not all(map(math.isfinite, (pose.x, pose.y, pose.yaw)))
        ):
            return []
        key = _view_name(target_key(text))
        if len(key) < 2:
            return []
        groups = []
        for ref, label, point, _ in self._registered_visits(site, run):
            name = _view_name(label)
            exact = name == key
            if len(name) < 2 or not (
                exact or _less_specific(key, name) or _less_specific(name, key)
            ):
                continue
            dx, dy = point[0] - pose.x, point[1] - pose.y
            if not math.isfinite(dx + dy) or math.hypot(dx, dy) < 0.7:
                continue
            angle = math.remainder(math.atan2(dy, dx) - pose.yaw, math.tau)
            # Complete linkage prevents a chain of individually close observations
            # from joining two distant landmarks. One trip contributes one vote.
            for group in groups:
                if all(
                    math.dist(point, other) <= 1.5
                    and abs(math.remainder(angle - a, math.tau)) <= math.radians(25)
                    for other, a, _ in group.values()
                ):
                    break
            else:
                group = {}
                groups.append(group)
            if ref not in group or (exact and not group[ref][2]):
                group[ref] = (point, angle, exact)
        candidates = [
            dict(
                _view_cue([a for _, a, _ in g.values()]),
                exact=any(e for _, _, e in g.values()),
            )
            for g in groups
        ]
        ranked = []
        for cue in sorted(
            candidates,
            key=lambda c: (not c["exact"], -c["observations"], abs(c["bearing_deg"])),
        ):
            # Collinear but distant places need a single scan, not pooled support.
            if all(
                abs(math.remainder(cue["bearing_deg"] - other["bearing_deg"], 360)) > 5
                for other in ranked
            ):
                ranked.append(cue)
        return ranked

    def survey_hint(self, site, run, text, pose, rev):
        """Use historical approach positions for a scan direction only."""
        from planner import target_key
        from site_scan import agree, anchor

        def nearby(trip, point, current=False):
            rows = self.db.execute(
                """SELECT f.x,f.y,f.yaw,s.fix FROM route_frames f
                LEFT JOIN scan_observations s ON s.frame=f.id AND s.rev=?
                WHERE f.site=? AND f.run=? ORDER BY f.id DESC LIMIT ?""",
                (rev, site, trip, 9 if current else -1),
            )
            fixes = []
            for x, y, a, raw in rows:
                if not raw:
                    continue
                fix = json.loads(raw)
                if (
                    fix
                    and len(fix) == 4
                    and fix[3] >= 12
                    and all(math.isfinite(n) for n in (x, y, a, *fix))
                ):
                    fixes.append((x, y, a, fix))
            if not fixes:
                return
            if not current:
                fixes.sort(key=lambda r: math.dist(point, r[:2]))
            base = fixes[0]
            if math.dist(point, base[:2]) > 1.5:
                return
            for other in fixes[1:]:
                gap = math.dist(base[:2], other[:2])
                if gap > 3.5 or not agree(base, other):
                    break
                if (
                    gap >= 0.35
                    or abs(math.remainder(base[2] - other[2], math.tau)) > 0.45
                ):
                    return anchor(base)

        t = nearby(run, (pose.x, pose.y), True)
        if not t:
            return
        here = t.point(pose.x, pose.y)

        def normalize(name):
            return target_key(name).replace("旁的", "旁")

        key = normalize(text)
        if not key:
            return
        bearings = []
        for trip, label, raw in self.db.execute(
            """SELECT v.run,v.alias,v.approach FROM trusted_visits v
              WHERE v.site=? AND v.run<>? AND v.approach IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM assessments a WHERE a.site=v.site AND a.run=v.run AND json_extract(a.data,'$.exclude_learning')=1)
              AND NOT EXISTS (SELECT 1 FROM navigation_exclusions x WHERE x.site=v.site AND x.run=v.run)
              ORDER BY visit_id DESC""",
            (site, run),
        ):
            if normalize(label) != key:
                continue
            point = json.loads(raw)
            if not point:
                continue
            old = nearby(trip, point)
            if not old:
                continue
            x, y = old.point(*point)
            if math.dist((x, y), here) < 0.7:
                return
            angle = math.remainder(
                math.atan2(y - here[1], x - here[0]) - pose.yaw - t.yaw, math.tau
            )
            if any(abs(math.remainder(angle - b, math.tau)) > 0.5 for b in bearings):
                return
            bearings.append(angle)
        if bearings:
            mean = math.atan2(
                sum(map(math.sin, bearings)), sum(map(math.cos, bearings))
            )
            return dict(
                source="survey_view",
                bearing_deg=round(math.degrees(mean), 2),
                observations=len(bearings),
            )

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
