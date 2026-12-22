"""Replay localization against a *different* mission, with no motor or API access."""

import argparse
import json
import sqlite3
import time
from pathlib import Path
from statistics import median

from relocalize import locate, query_features, track_registration


def return_queries(db, source):
    site, ref = exactly_one(
        db.execute(
            "select site,run from sfm_maps where substr(run,1,?)=?",
            (len(source), source),
        )
    )
    return [
        row[0]
        for row in db.execute(
            "select distinct run from route_frames where site=? and run<>? and event='back' and jpeg is not null order by run",
            (site, ref),
        )
    ]


def by_leg(tags, fixes, aligned):
    result = {}
    for key, event in tags:
        counts = result.setdefault(
            "back" if event == "back" else "other", dict(frames=0, fixes=0, aligned=0)
        )
        counts["frames"] += 1
        counts["fixes"] += int(key in fixes)
        counts["aligned"] += int(key in aligned)
    return result


def benchmark(db, source, target, *, primary_only=False):
    site, ref, index = exactly_one(
        db.execute(
            "select site,run,features from sfm_maps where substr(run,1,?)=?",
            (len(source), source),
        )
    )
    (run,) = exactly_one(
        db.execute(
            "select distinct run from route_frames where site=? and substr(run,1,?)=?",
            (site, len(target), target),
        )
    )
    if run == ref:
        raise ValueError("建图和查询必须使用不同路线")
    if primary_only:
        from io import BytesIO

        import numpy as np

        with np.load(BytesIO(index), allow_pickle=False) as archive:
            if "counts" in archive:
                n = int(archive["counts"][0])
                blob = BytesIO()
                np.savez_compressed(
                    blob,
                    params=archive["params"],
                    features=archive["features"][:n],
                    xyz=archive["xyz"][:n],
                )
                index = blob.getvalue()
    durations = []
    gap = longest_gap = reacquired = 0
    tracked = []
    held = []
    aligned = []
    hits = []
    tags = []
    for k, x, y, a, image, event in db.execute(
        "select id,x,y,yaw,jpeg,event from route_frames where site=? and run=? and jpeg is not null order by id",
        (site, run),
    ):
        tags.append((k, event))
        start = time.perf_counter()
        pose = locate(index, query_features(image))
        durations.append((time.perf_counter() - start) * 1000)
        tracked.append((pose, x, y, a))
        estimate = track_registration(tracked[-11:])
        if estimate and estimate[1]:
            held.append(k)
        if estimate and not estimate[1]:
            aligned.append(k)
        if not pose:
            gap += 1
            longest_gap = max(longest_gap, gap)
        else:
            if hits and gap:
                reacquired += 1
            gap = 0
            hits.append(k)

    return dict(
        reference=ref,
        query=run,
        frames=len(durations),
        primary_only=primary_only,
        longest_gap=longest_gap,
        reacquired=reacquired,
        fixes=hits,
        consistent_windows=aligned,
        bridged=held,
        by_leg=by_leg(tags, hits, aligned),
        median_ms=round(median(durations), 1),
    )


def exactly_one(rows):
    rows = list(rows)
    if len(rows) != 1:
        raise ValueError("需唯一匹配当前场地中的一条记录")
    return rows[0]


def replay_boundary(db, source, target, through, step):
    """Use only the query prefix, no future goal observations or graph joins."""
    from live import Live, Run
    from planner import Journey
    from trail import Mark, Pose

    site, ref, index = exactly_one(
        db.execute(
            "select site,run,features from sfm_maps where substr(run,1,?)=?",
            (len(source), source),
        )
    )
    (run,) = exactly_one(
        db.execute(
            "select distinct run from route_frames where site=? and substr(run,1,?)=? and id=?",
            (site, len(target), target, through),
        )
    )
    if run == ref:
        raise ValueError("不能用本次路线建图后进行前缀回放")
    (cutoff,) = exactly_one(
        db.execute(
            """select json_extract(data,'$.stamp') from run_events
        where site=? and run=? and json_extract(data,'$.kind')='frame' and json_extract(data,'$.key')=?""",
            (site, run, through),
        )
    )
    c = Live(":memory:")
    c.site = site
    tmp = c.db.db
    rows = db.execute(
        "select * from route_frames where site=? and run=? and id<=? order by id",
        (site, run, through),
    )
    for row in rows:
        tmp.execute(
            "insert into route_frames values(" + ",".join("?" * len(row)) + ")", row
        )
    tmp.executemany(
        "insert into map_rays values(?,?,?,?,?,?,?,?)",
        db.execute(
            "select * from map_rays where site=? and (run=? or (run=? and stamp<=?))",
            (site, ref, run, cutoff),
        ),
    )
    (goal,) = exactly_one(
        tmp.execute(
            "select distinct goal from map_rays where run=? and step=?", (run, step)
        )
    )
    r = Run(c)
    try:
        r.j = Journey([dict(kind="go", goal=goal) for _ in range(step + 1)], None)
        r.j.index = step
        r.executive.enter(step, r.j.current)
        r.trail.id = run
        g = c.feedback.track.generation
        r.trail.bind(g)
        frames = tmp.execute(
            "select id,x,y,yaw,jpeg,node from route_frames order by id"
        ).fetchall()
        r.trail.points = [
            Mark(k, Pose(x, y, a), node) for k, x, y, a, _, node in frames
        ]
        pose = r.trail.points[-1].pose
        # Only the geometry selector reads this flag. Never authorize a motor.
        r.drive = True
        before = r.look_direction(pose, g)
        samples = [row[:5] for row in reversed(frames)]
        from relocalize import register_maps

        matches = register_maps(samples, [(ref, index)], {})
        c.db.spatial.register(site, run, matches)
        return dict(
            through=through,
            step=step,
            before=before,
            after=r.look_direction(pose, g),
            hint=r.map_hint(pose, g),
        )
    finally:
        r.tools.close()
        c.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source")
    ap.add_argument("target", nargs="?")
    ap.add_argument(
        "--returns", action="store_true", help="逐条回放同场地其他带返程采样的任务"
    )
    ap.add_argument("--db", type=Path, default=Path(".runtime/places.db"))
    ap.add_argument(
        "--primary-only", action="store_true", help="只使用最大配准片段作对照"
    )
    ap.add_argument("--through", type=int)
    ap.add_argument("--step", type=int, default=1)
    args = ap.parse_args()
    if args.returns == bool(args.target) or args.returns and args.through:
        ap.error("指定一条查询路线或使用 --returns 批量回放")
    if args.primary_only and args.through:
        ap.error("--primary-only 仅用于定位回放")
    db = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    if args.returns:
        for run in return_queries(db, args.source):
            print(
                json.dumps(
                    benchmark(db, args.source, run, primary_only=args.primary_only)
                ),
                flush=True,
            )
        raise SystemExit(0)
    result = (
        replay_boundary(db, args.source, args.target, args.through, args.step)
        if args.through
        else benchmark(db, args.source, args.target, primary_only=args.primary_only)
    )
    print(json.dumps(result))
