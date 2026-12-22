"""Replay stopped visual evidence on autonomous runs only. No control or API calls."""

import argparse
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import time

import boundary
from planner import verified_descriptions
import relocalize
from spatial import SequenceCache, SpatialMap, match_sequences
from trail import Mark, Pose
import vocabulary


def audit(db, run):
    (site,) = db.execute(
        "select distinct site from run_events where run=?", (run,)
    ).fetchone()
    rows = [
        json.loads(r[0])
        for r in db.execute(
            "select data from run_events where site=? and run=? order by id",
            (site, run),
        )
    ]
    frames = db.execute(
        "select id,x,y,yaw,jpeg,node from route_frames where site=? and run=? order by id",
        (site, run),
    ).fetchall()
    if not frames or not frames[0][-1]:
        raise ValueError("缺少本趟起点")
    start = Mark(frames[0][0], Pose(*frames[0][1:4]), frames[0][-1])
    _, hist = SpatialMap.sequences(db, site, run)
    old = {
        ref: db.execute(
            "select id,x,y,yaw,jpeg from route_frames where site=? and run=? order by id desc limit 18",
            (site, ref),
        ).fetchall()[::-1]
        for ref in hist
    }
    comparison = {}
    for name, index in [("tail", old), ("anchors", hist)]:
        cache = SequenceCache()
        counts = [
            len(
                match_sequences(
                    [f[:5] for f in frames[max(0, k - 6) : k]], index, cache
                )
            )
            for k in range(3, len(frames) + 1)
        ]
        comparison[name] = dict(
            references=sum(map(len, index.values())),
            windows=len(counts),
            matched_windows=sum(bool(n) for n in counts),
            matches=sum(counts),
        )
    maps = db.execute(
        """select run,features from sfm_maps m where site=? and run<>? and
        (select max(id) from route_frames f where f.site=m.site and f.run=m.run)<? order by m.rowid desc limit 3""",
        (site, run, start.id),
    ).fetchall()
    cache = {}
    if maps:
        relocalize.register_maps([frames[0][:5]], maps, cache)
    checks = []
    terminal = None
    fusion = {}
    goals = {}
    locks = {}
    for i, e in enumerate(rows):
        k, step = e["kind"], e.get("step")
        if k == "step":
            goals[step] = e["goal"]
            terminal = None
        if k == "route_stop":
            terminal = e if e["terminal"] and e["frame"] == start.id else None
        if k in ("request", "segment_start"):
            terminal = None
        if k == "landmark_lock":
            locks[step] = e["identity"]
        if k == "fusion":
            fusion[e["stamp"]] = e["result"]
        if k != "review_frame" or e["tool"] != "observe" or step not in goals:
            continue
        row = db.execute(
            "select jpeg from run_rgb where site=? and run=? and stamp=?",
            (site, run, e["stamp"]),
        ).fetchone()
        if not row:
            continue
        jpeg = row[0]
        t = time.monotonic()
        item = dict(at=e["at"][11:19], step=step)
        if terminal:
            # Last odometry sample at the stop request, not a measured rest pose.
            item["home_votes"] = relocalize.verify_home(
                start, Pose.from_row(terminal["pose"]), maps, cache, jpeg
            )
        elif vocabulary.query_label(goals[step]):
            record = next(
                (
                    r
                    for r in rows[i + 1 :]
                    if r["kind"] in ("cloud", "review_frame", "step")
                ),
                {},
            )
            guide = record.get("guide") or {}
            dest = guide.get("next_place")
            ctx = dict(
                current=dict(kind="revisit" if guide else "go", goal=goals[step]),
                route=guide,
                destination=dest,
                locked_identity=locks.get(step),
                detail_x=e.get("detail_x"),
            )
            hit = vocabulary.observe(jpeg, ctx).get(-1)
            item["detected"] = bool(hit)
            if hit:
                item.update(
                    x=hit["x"], score=hit["score"], tile=hit.get("tiled", False)
                )
                f = fusion.get(e["stamp"], {})
                located = (
                    f.get("status") == "方向一致"
                    and f.get("place") == dest
                    and f.get("visibility", 0) >= 0.9
                    and f.get("similarity", 0) >= 0.60
                    and f.get("frame") == guide.get("frame")
                )
                obs = boundary.bound_revisit(
                    ctx, hit, verified_descriptions(rows[:i]).get(dest), located
                )
                if obs:
                    item["approach_candidate"] = obs["instruction"]
        else:
            continue
        item["ms"] = round(1000 * (time.monotonic() - t))
        checks.append(item)
    return dict(run=run, comparison=comparison, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--db", type=Path, default=Path(".runtime/places.db"))
    args = parser.parse_args()
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        print(json.dumps(audit(db, args.run), ensure_ascii=False))
