"""Reversible route/scan priors and observation lessons. Never produces trajectories."""

from collections import defaultdict
import json
import math
import os
import re
import statistics

import intent
from atlas import goal_key, transforms

ACTIONS = ("scan_left", "scan_right", "retreat")
VALUE = {"reacquired": 1.0, "unchanged": -1.0, "failed": -1.0, "new_view": 0.0}
CONFLICTS = ("reference_rejected", "instance_conflict", "landmark_conflict")


def install(db):
    db.executescript("""
        CREATE INDEX IF NOT EXISTS recent_recovery ON site_experience(site,at DESC)
          WHERE kind='recovery_evidence';
        CREATE TABLE IF NOT EXISTS route_examples(
          site TEXT,run TEXT,first INTEGER,last INTEGER,step INTEGER,retries INTEGER,
          PRIMARY KEY(site,run,first,last));
        CREATE VIEW IF NOT EXISTS reviewed_routes AS
          SELECT r.site,r.run,r.step,coalesce(x.anchor,p.a) AS a,coalesce(y.anchor,p.b) AS b,
                 p.distance, r.retries
          FROM route_examples r JOIN usable_passages p USING(site,run,first,last)
          JOIN assessments l USING(site,run)
          LEFT JOIN map_aliases x ON x.site=p.site AND x.frame=p.first
          LEFT JOIN map_aliases y ON y.site=p.site AND y.frame=p.last
          WHERE json_extract(l.data,'$.outcome')='success'
            AND json_type(l.data,'$.collision')='false'
            AND json_extract(l.data,'$.interventions')=0
            AND coalesce(json_extract(l.data,'$.exclude_learning'),0)=0
            AND NOT EXISTS (SELECT 1 FROM blocked b WHERE b.site=r.site AND
              ((b.a=p.a AND b.b=p.b) OR (b.a=coalesce(x.anchor,p.a) AND b.b=coalesce(y.anchor,p.b))));
        CREATE TABLE IF NOT EXISTS recovery_examples(
          site TEXT, run TEXT, step INTEGER, goal TEXT, strategy TEXT,
          x REAL,y REAL,yaw REAL, effect TEXT, stamp REAL,
          PRIMARY KEY(site,run,step,stamp));
        CREATE INDEX IF NOT EXISTS recovery_lookup ON recovery_examples(site,goal);
        CREATE VIEW IF NOT EXISTS reviewed_examples AS
          SELECT r.* FROM recovery_examples r JOIN assessments a USING(site,run)
          WHERE json_extract(a.data,'$.outcome')='success'
            AND json_type(a.data,'$.collision')='false'
            AND json_extract(a.data,'$.interventions')=0
            AND coalesce(json_extract(a.data,'$.exclude_learning'),0)=0
            AND NOT EXISTS(SELECT 1 FROM rejected_visits v WHERE v.site=r.site AND v.run=r.run)
            AND NOT EXISTS(SELECT 1 FROM demos d WHERE d.site=r.site AND d.run=r.run);
    """)


def eligible(label, events):
    return (
        label.get("outcome") == "success"
        and label.get("collision") is False
        and label.get("interventions") == 0
        and not label.get("corrections")
        and not label.get("exclude_learning")
        and bool(events)
        and events[0]["kind"] == "start"
        and events[-1]["kind"] == "finish"
        and not events[-1].get("initial_message")
        and any(e["kind"] == "request" and any(e.get("speed", ())) for e in events)
        and not any(
            e["kind"]
            in (
                "collision",
                "teleop",
                "feedback_fault",
                "exception",
                "takeover",
                "link_down",
                "stop_fault",
                "link_wait",
                "goal_interrupted",
                "front_brake",
            )
            for e in events
        )
    )


# Every consumer (including the audit) checks the original terminal event. A late
# stop correction can supersede the summary without rebuilding the derived tables.
_PRIOR = """
    r.site=:site AND r.run<>:current
    AND EXISTS (SELECT 1 FROM site_experience s WHERE s.site=r.site AND s.run=r.run
       AND s.kind='finish' AND s.at<:start)
    AND NOT EXISTS (SELECT 1 FROM navigation_exclusions x WHERE x.site=r.site AND x.run=r.run)
    AND NOT EXISTS (SELECT 1 FROM assessments a WHERE a.site=r.site AND a.run=r.run
       AND json_extract(a.data,'$.exclude_learning')=1)
    AND NOT EXISTS (SELECT 1 FROM site_experience e WHERE e.site=r.site AND e.run=r.run
       AND e.kind IN ('teleop','collision','takeover','feedback_fault','stop_fault','link_down','exception'))
    AND coalesce((SELECT id<:first AND json_extract(data,'$.kind')='finish'
         AND json_type(data,'$.initial_message') IS NULL
       FROM run_events l WHERE l.site=r.site AND l.run=r.run ORDER BY id DESC LIMIT 1),1)
"""


def _cutoff(db, site, current=""):
    """Time *and* ingestion order. Replay must not use subsequent trials."""
    row = db.execute(
        """select id,json_extract(data,'$.at') from run_events
                         where site=? and run=? order by id limit 1""",
        (site, current),
    ).fetchone()
    return dict(
        site=site,
        current=current,
        first=row[0] if row else 2**63 - 1,
        start=(row and row[1]) or "9999",
    )


def _owner(e):
    return (
        e.get("step"),
        goal_key(e.get("goal") or ""),
        e.get("goal_epoch"),
        e.get("goal_generation"),
    )


def _same_instance(e, v):
    return all(
        not e.get(k) or not v.get(k) or e[k] == v[k]
        for k in ("memory_id", "instance_node")
    )


def refresh(db, site, label, events):
    run = label["run"]
    db.execute("DELETE FROM recovery_examples WHERE site=? AND run=?", (site, run))
    db.execute("DELETE FROM route_examples WHERE site=? AND run=?", (site, run))
    if not eligible(label, events):
        return
    learn_routes(db, site, run, events)
    verified = {}
    for e in reversed(events):
        step = e.get("step")
        if e["kind"] == "verified" and e.get("task_kind") == "go" and e.get("node"):
            verified[step] = e
        if e["kind"] not in (*CONFLICTS, "recovery_evidence", "replan", "subgoal"):
            continue
        # A new intervention breaks credit assignment. Seeing any candidate does
        # not mean the previous action recovered the eventually verified instance.
        v = verified.pop(step, None)
        if (
            not v
            or e["kind"] != "recovery_evidence"
            or _owner(e) != _owner(v)
            or not _same_instance(e, v)
        ):
            continue
        strategy = e.get("strategy")
        effect = e.get("effect")
        goal = _owner(e)[1]
        p = e.get("origin") or {}
        if (
            not goal
            or strategy not in ACTIONS
            or not VALUE.get(effect)
            or not _finite_pose(p)
            or e.get("stamp") is None
        ):
            continue
        if effect == "reacquired" and (
            e.get("visible") is False or e.get("productive") is False
        ):
            continue
        db.execute(
            "INSERT OR IGNORE INTO recovery_examples VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                site,
                run,
                step,
                goal,
                strategy,
                p["x"],
                p["y"],
                p["yaw"],
                effect,
                e["stamp"],
            ),
        )


def _finite_pose(p):
    return all(
        isinstance(p.get(k), (float, int)) and math.isfinite(p[k])
        for k in ("x", "y", "yaw")
    )


def _topic(text):
    """Normalize search phrasing for observation lessons only. Keep relations and endpoints."""
    text = re.sub(r"^(?:请)?自主探索[，,、]?", "", text.strip())
    key = goal_key(text)
    key = re.sub(
        r"^(?:一[间辆个把台座])?([\w]{2,20})(?:[，,]|并)走到(?:其|它|该\1)(门口|入口|门前|门外)?$",
        r"\1\2",
        key,
    )
    return re.sub(r"(旁|附近|左侧|右侧)的", r"\1", key)


def _observations(db, cutoff, goal, key=_topic):
    # Read only a bounded recent history. No unreviewed trial can contribute a
    # positive action or a map edge. Discard raw text and unrecognized outcomes.
    topic = key(goal)
    if not topic:
        return
    for ref, raw in db.execute(
        f"""SELECT r.run,r.detail FROM site_experience r
            WHERE r.kind='recovery_evidence' AND {_PRIOR}
            ORDER BY r.at DESC,r.rowid DESC LIMIT 256""",
        cutoff,
    ):
        e = json.loads(raw)
        if (
            e.get("effect") in VALUE
            and e.get("strategy") in (*ACTIONS, "restart_leg")
            and key(e.get("goal") or "") == topic
        ):
            yield ref, e


def _unseen(e):
    return e["effect"] in ("unchanged", "new_view") and e.get("visible") is False


def _confirmed(db, site, ref, e):
    """Only the next result for this step may corroborate seeing this candidate."""
    row = db.execute(
        """SELECT detail FROM site_experience WHERE site=? AND run=? AND step=?
           AND kind IN ('replan','verified','recovery_evidence') AND at>?
           ORDER BY at,rowid LIMIT 1""",
        (site, ref, e.get("step"), e.get("at", "")),
    ).fetchone()
    if not row:
        return False
    v = json.loads(row[0])
    return bool(
        v["kind"] == "verified"
        and v.get("task_kind") == "go"
        and v.get("node")
        and _owner(v) == _owner(e)
        and _same_instance(e, v)
    )


def reflection(db, site, run, goal):
    """Return an observation hint for an already scheduled semantic query, never an action."""
    if os.getenv("LIGHTRUA_LEARNING", "1") == "0":
        return
    runs = []
    unseen = reacquired = unverified = failed = 0
    for ref, e in _observations(db, _cutoff(db, site, run), goal):
        recovered = e["effect"] == "reacquired" and e.get("visible") is True
        if not (_unseen(e) or recovered or e["effect"] == "failed"):
            continue
        if ref not in runs:
            if len(runs) >= 4:
                continue
            runs.append(ref)
        if _unseen(e):
            unseen += 1
        elif e["effect"] == "failed":
            failed += 1
        elif recovered:
            reacquired += 1
            if not _confirmed(db, site, ref, e):
                unverified += 1
    if not (unseen or unverified or failed):
        return
    if intent.endpoint_kind(goal) == "threshold":
        focus = "请区分入口位置和室内用途，分别描述门框、标识与室内陈设，注明哪项在本帧不可见。"
    elif unverified:
        focus = "以往出现过候选重现但未核实的情况。请描述本帧实例特征、相邻参照和相对位置，区分相似目标。"
    elif unseen:
        focus = "此前换视角后曾未见目标。请区分当前可见线索与重复背景，避免沿用旧方位。"
    else:
        focus = "此前恢复动作未完成。请以本帧为准，不假设已到达预期观察位置。"
    return dict(
        runs=runs,
        attempts=unseen + reacquired + failed,
        unseen=unseen,
        reacquired=reacquired,
        unverified=unverified,
        failed=failed,
        focus=focus,
    )


def scores(db, site, run, goal, pose, frames=None, *, baseline=None):
    if os.getenv("LIGHTRUA_LEARNING", "1") == "0" or pose is None:
        return {}, {}
    cutoff = _cutoff(db, site, run)
    rows = db.execute(
        f"""SELECT run,strategy,x,y,yaw,effect FROM reviewed_examples r
          WHERE {_PRIOR} AND goal=:goal ORDER BY run,stamp""",
        {**cutoff, "goal": goal_key(goal)},
    ).fetchall()
    misses = [
        (ref, e)
        for ref, e in _observations(db, cutoff, goal, key=goal_key)
        if _unseen(e)
        and e["strategy"].startswith("scan_")
        and _finite_pose(e.get("view") or {})
    ]
    if not rows and not misses:
        return {}, {}
    if frames is None:
        frames = transforms(db, site, run)
    heading = pose.yaw if baseline is None else baseline
    votes = defaultdict(dict)
    for ref, action, x, y, yaw, effect in rows:
        t = frames.get(ref)
        if (
            action not in ("scan_left", "scan_right")
            or not t
            or math.dist(t.point(x, y), (pose.x, pose.y)) > 0.85
            or abs(math.remainder(t.yaw + yaw - heading, math.tau)) > 0.40
        ):
            continue
        if VALUE[effect]:
            # Conflicting outcomes in one traversal are not independent votes.
            vote = VALUE[effect]
            votes[action][ref] = min(vote, votes[action].get(ref, vote))
    scores = {
        name: sum(v.values()) / (len(v) + 2) for name, v in votes.items() if len(v) >= 2
    }
    refs = {name: list(votes[name]) for name in scores}
    for ref, e in misses:
        t = frames.get(ref)
        p = e["view"]
        if not t or math.dist(t.point(p["x"], p["y"]), (pose.x, pose.y)) > 0.6:
            continue
        for name, offset in (("scan_left", 35), ("scan_right", -35)):
            if votes.get(name):
                continue
            if (
                abs(
                    math.remainder(
                        p["yaw"] + t.yaw - heading - math.radians(offset), math.tau
                    )
                )
                < 0.30
            ):
                sources = refs.setdefault(name, [])
                if ref not in sources and len(sources) < 2:
                    sources.append(ref)
                    scores[name] = -0.10 * len(sources)
    return scores, refs


def review(db, site, run):
    rows = db.execute(
        f"""SELECT step,goal,strategy,effect,stamp FROM reviewed_examples r
                       WHERE {_PRIOR} AND run=:ref ORDER BY step,stamp""",
        {**_cutoff(db, site), "ref": run},
    )
    return [
        dict(step=s, goal=g, strategy=a, effect=e, stamp=t) for s, g, a, e, t in rows
    ]


def leg_penalty(events):
    """One imperfect leg must not promote a shortcut even after eventual success."""
    return int(
        any(
            (
                e["kind"] == "progress_review"
                and e.get("state") in ("overshot", "deviating")
            )
            or (
                e["kind"] == "recovery_evidence"
                and e.get("effect") in ("unchanged", "failed")
            )
            or e["kind"] in (*CONFLICTS, "route_failure", "recovery_exhausted")
            or (e["kind"] == "replan" and e.get("strategy") == "restart_leg")
            for e in events
        )
    )


def learn_routes(db, site, run, events):
    # One measured leg with a unique end visit. No action sequence is replayed.
    confirmed = defaultdict(list)
    retries = defaultdict(int)
    by_leg = defaultdict(list)
    for e in events:
        epoch = e.get("step"), e.get("goal_epoch")
        by_leg[epoch].append(e)
        if e["kind"] == "replan_result":
            retries[epoch] += 1
        if e["kind"] == "verified" and e.get("task_kind") in (
            "go",
            "return",
            "revisit",
        ):
            confirmed[e.get("node")].append(epoch)
    edges = db.execute(
        """select p.first,p.last,p.b from usable_passages p
        join passage_frames f using(site,run,first,last)
        join route_frames a on a.site=p.site and a.run=p.run and a.id=p.first and a.node=p.a
        join route_frames b on b.site=p.site and b.run=p.run and b.id=p.last and b.node=p.b
        where p.site=? and p.run=? and p.distance>0 and p.first<p.last
        and json_array_length(f.frames)>=2 and json_extract(f.frames,'$[0]')=p.first
        and json_extract(f.frames,'$[#-1]')=p.last""",
        (site, run),
    ).fetchall()
    for first, last, node in edges:
        if len(confirmed[node]) != 1 or sum(b == node for _, _, b in edges) != 1:
            continue
        key = confirmed[node][0]
        db.execute(
            "INSERT INTO route_examples VALUES(?,?,?,?,?,?)",
            (
                site,
                run,
                first,
                last,
                key[0],
                max(retries[key], leg_penalty(by_leg[key])),
            ),
        )


def route_review(db, site, run):
    return [
        dict(step=i, a=a, b=b, distance=d, retries=n)
        for i, a, b, d, n in db.execute(
            f"SELECT step,a,b,distance,retries FROM reviewed_routes r WHERE {_PRIOR} AND run=:ref ORDER BY step",
            {**_cutoff(db, site), "ref": run},
        )
    ]


def route_priors(db, site, run=""):
    """Small, reversible tie-breaker, never a source of reachability or free cells."""
    if (
        os.getenv("LIGHTRUA_LEARNING", "1") == "0"
        or not db.execute(
            "select 1 from sqlite_master where name='reviewed_routes'"
        ).fetchone()
    ):
        return {}
    groups = defaultdict(dict)
    for a, b, ref, d, n in db.execute(
        f"""select a,b,run,max(distance),max(retries) from reviewed_routes r
        where {_PRIOR} and a!=b group by a,b,run order by run""",
        _cutoff(db, site, run),
    ):
        groups[a, b][ref] = (d, n)
    priors = {}
    for edge, trips in groups.items():
        if len(trips) < 2:
            continue
        distances, counts = zip(*trips.values())
        median = statistics.median(distances)
        # Same endpoints may describe unrelated corridors. No boost on disagreement.
        if max(distances) - min(distances) > 0.20 * median:
            continue
        reliability = sum(1 if n == 0 else -1 for n in counts) / (len(counts) + 2)
        if reliability:
            priors[edge] = dict(
                factor=1.0 - 0.08 * reliability, runs=list(trips), median_m=median
            )
    return priors


def edge_factor(priors, edge, length):
    prior = priors.get(edge)
    if not prior or abs(length - prior["median_m"]) > 0.2 * prior["median_m"]:
        return 1.0
    return prior["factor"]
