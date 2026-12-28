"""Read-only audit. Reconstruct hints only from evidence available on entry."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from spatial import SpatialMap, match_sequences, path_length, simplify_return
from trail import Mark, Pose
from turns import missing_final_heading


def latency(events):
    samples = {}
    prev = None
    moving = False
    for e in events:
        kind = e["kind"]
        if kind == "segment":
            moving = e.get("task") == "vlnce"
            prev = None
        if kind in ("brake", "segment_end", "route_stop"):
            prev = None
            if kind == "segment_end":
                moving = False
        if not moving:
            continue
        if kind == "request":
            now = e.get("t") if any(e.get("speed", [])) else None
            if now is not None and prev is not None and now > prev:
                samples.setdefault("request_interval", []).append(1000 * (now - prev))
            prev = now
        if kind == "prediction":
            age = e.get("age_ms")
            engine = e.get("prediction", {}).get("ms")
            if age is not None and engine is not None and age >= engine:
                samples.setdefault("outside_engine", []).append(age - engine)
            for key, value in (
                ("age", age),
                ("engine", engine),
                ("picked_age", e.get("picked_age_ms")),
                ("prepare", e.get("prepare_ms")),
                ("roundtrip", e.get("roundtrip_ms")),
            ):
                if value is not None:
                    samples.setdefault(key, []).append(value)
    return {
        key: dict(
            n=len(v),
            p50=round(float(np.percentile(v, 50)), 1),
            p95=round(float(np.percentile(v, 95)), 1),
        )
        for key, v in samples.items()
    }


def arc_audit(events):
    """Find issued commands opposed to a persistent local bend. No synthetic motion."""
    from course import LocalCourse

    active = False
    candidates = {}
    row = dict(x=0, y=0, yaw=0)
    output = []
    for e in events:
        kind = e["kind"]
        if kind in ("segment", "segment_end", "brake"):
            candidates.clear()
            if kind != "brake":
                active = (
                    kind == "segment"
                    and e.get("task") == "vlnce"
                    and not e.get("guide")
                )
        if not active:
            continue
        if kind == "prediction" and e.get("stamp") is not None:
            pred = e.get("prediction", {})
            if (
                not pred.get("waypoints")
                or len(pred.get("speed", [])) != 3
                or pred.get("stop", True)
            ):
                continue
            co = LocalCourse()
            command = co.command(pred, row)
            if co.mode == "近段转向融合":
                candidates[e["stamp"]] = dict(
                    step=e.get("step", 0) + 1,
                    stamp=e["stamp"],
                    first_yaw_rate=pred["speed"][2],
                    ref_yaw_rate=round(command[2], 4),
                    opposed_requests=0,
                )
        if (
            kind == "request"
            and e.get("frame") in candidates
            and len(e.get("speed", [])) == 3
        ):
            item = candidates[e["frame"]]
            if e["speed"][2] * item["ref_yaw_rate"] < 0:
                if not item["opposed_requests"]:
                    output.append(item)
                item["opposed_requests"] += 1
    return output


def analyze(events):
    events = list(events)
    report = dict(
        missing_final_heading=missing_final_heading(events),
        latency_ms=latency(events),
        opposed_arcs=arc_audit(events),
        episodes=0,
        predictions=0,
        visual_stops=0,
        cloud_calls=0,
        cloud_ms=0,
        mid_segment_calls=0,
        hints=[],
        replans=0,
        grid_alternatives=0,
        yaw_damping=0,
        moving_aim=0,
    )
    moving = False
    pose = None
    reviews = {}
    with closing(sqlite3.connect(":memory:")) as db:
        spatial = SpatialMap(db)
        for e in events:
            kind = e["kind"]
            step = e.get("step")
            if (
                isinstance(step, int)
                and step >= 0
                and kind in ("step", "cloud", "brake", "growth_lost", "endpoint_check")
            ):
                row = reviews.setdefault(
                    step,
                    dict(
                        step=step + 1,
                        cloud_calls=0,
                        cloud_ms=0,
                        brakes=0,
                        track_losses=0,
                        local_endpoints=0,
                    ),
                )
                if kind == "cloud":
                    row["cloud_calls"] += 1
                    row["cloud_ms"] += e.get("ms") or 0
                elif kind == "brake":
                    row["brakes"] += 1
                elif kind == "growth_lost":
                    row["track_losses"] += 1
                elif kind == "endpoint_check" and e.get("local"):
                    row["local_endpoints"] += 1
            if kind == "segment":
                moving = e.get("task") == "vlnce"
                report["episodes"] += int(moving)
            elif kind == "segment_end":
                moving = False
            elif kind == "cloud_start" and moving:
                report["mid_segment_calls"] += 1
            elif kind == "cloud":
                report["cloud_calls"] += 1
                report["cloud_ms"] += e.get("ms") or 0
            elif kind == "visual_stop":
                report["visual_stops"] += 1
            elif kind == "prediction" and moving:
                report["predictions"] += 1
            elif kind in ("replan", "grid_replan", "route_reorient"):
                report["replans"] += 1
                report["grid_alternatives"] += int(
                    kind == "grid_replan" and bool(e.get("points"))
                )
            elif kind == "yaw_damping":
                report["yaw_damping"] += 1
            elif kind == "moving_aim":
                report["moving_aim"] += 1
            elif kind == "sighting" and e.get("pose"):
                spatial.note(
                    "archive",
                    "run",
                    e["target_step"],
                    "",
                    e["stamp"],
                    Pose(**e["pose"]),
                    e["image_x"],
                )
            elif kind == "frame" and e.get("pose"):
                pose = Pose(**e["pose"])
            elif kind == "step" and pose:
                hint = spatial.hint("archive", "run", e["step"], "", pose)
                if hint:
                    report["hints"].append(dict(step=e["step"] + 1, **hint))
    report["reviews_by_step"] = list(reviews.values())
    return report


def growth_boundaries(db, run):
    """Replay only recorded observations and subsequent inference inputs."""
    from harness import approach_boundary
    from instance import BoxFlow, Growth, turn_shift

    def rgb(stamp):
        row = db.execute(
            "select jpeg from run_rgb where run=? and stamp=?", (run, stamp)
        ).fetchone()
        return row and row[0]

    # A visual_hint is logged after its prediction but uses the pose paired
    # with that exposure. Never carry a pose across a gap, segment or reset.
    exposure_poses = {}
    segment = None
    for (raw,) in db.execute(
        "select data from run_events where run=? order by id", (run,)
    ):
        e = json.loads(raw)
        if e["kind"] == "segment":
            segment = e["t"]
        elif e["kind"] == "visual_hint" and e.get("pose"):
            exposure_poses[segment, e["stamp"]] = Pose.from_row(e["pose"])
    answer = seed = tracker = flow = None
    active_seed = watched_box = None
    moved = False
    seen = set()
    for (raw,) in db.execute(
        "select data from run_events where run=? order by id", (run,)
    ):
        e = json.loads(raw)
        kind = e["kind"]
        if kind == "step":
            active_seed = watched_box = answer = seed = tracker = flow = None
        elif kind == "local_pivot" or (kind == "cloud" and e.get("tool") == "observe"):
            answer = e.get("answer")
            seed = None
        elif kind == "landmark_lock":
            seed = e.get("stamp")
        elif kind == "box_watch":
            # The final seed can include the aligned local detector's correction.
            # At launch this event may follow segment, before the first prediction.
            watched_box = e["box"]
            if active_seed and e["step"] not in seen:
                flow = BoxFlow(active_seed, watched_box)
                watched_box = None
        elif kind == "segment":
            active_seed = tracker = flow = None
            segment = e["t"]
            pairs = []
            moved = False
            index = 0
            if (
                e["step"] not in seen
                and answer
                and seed
                and not e.get("guide")
                and e.get("task") == "vlnce"
                and not e.get("instruction", "")
                .lower()
                .startswith(("walk through ", "walk into ", "walk along "))
                and answer.get("target_visible")
                and answer.get("target_consistent")
                and answer.get("action") == "navigate"
            ):
                active_seed = ref = rgb(seed)
                tracker = Growth.start(
                    ref, answer.get("target_x"), answer.get("base_y")
                )
                flow = (
                    BoxFlow(ref, watched_box)
                    if watched_box
                    else BoxFlow.start(ref, answer)
                )
            seed = watched_box = answer = None
        elif kind == "segment_end":
            active_seed = seed = watched_box = tracker = flow = None
        elif kind == "request" and any(e["speed"]):
            moved = True
        elif kind in (
            "prediction",
            "goal_expansion",
            "box_expansion",
            "edge_reframe",
            "edge_unpaired",
        ) and (tracker or flow):
            index += 1
            frame = rgb(e["stamp"])
            if not frame:
                pairs = []
                continue
            epoch = e.get("goal_generation")
            pose = exposure_poses.get((segment, e["stamp"]))
            pairs = (
                (pairs[-1:] + [(e["step"], epoch, e["stamp"], pose)]) if pose else []
            )

            def shift(track):
                return turn_shift(pairs, e["step"], epoch, track.stamp, e["stamp"])

            hit = tracker and tracker.update(e["stamp"], frame, shift=shift(tracker))
            expanded = (
                flow
                and flow.update(e["stamp"], frame, shift=shift(flow)) is not None
                and flow.near
            )
            if not moved or not (hit or expanded or (flow and flow.review_on_loss)):
                continue
            info = (
                dict(
                    source="visual_edge" if tracker.edge else "visual_growth",
                    visual_decision=approach_boundary(tracker, flow, None),
                    seed=tracker.seed,
                    component=tracker.last,
                    rapid_expansion=tracker.rapid_expansion,
                )
                if hit
                else dict(
                    source="box_loss" if flow.review_on_loss else "box_flow",
                    box=flow.box.tolist(),
                )
            )
            yield dict(step=e["step"] + 1, stamp=e["stamp"], frame=index, **info)
            seen.add(e["step"])
            tracker = flow = None


def approach_boundaries(db, run):
    """Estimate the first review per step on sparse frames, never future fixes."""
    from atlas import Transform
    from route_memory import GoalEstimate, approach, turn_fixes

    target = GoalEstimate()
    fixes = {}
    earlier = {}
    pose_at = old_pose = None
    frame = prev_frame = key = None
    held = set()
    goal = answer = watch = pose = None
    seen = set()
    for site, raw in db.execute(
        "select site,data from run_events where run=? order by id", (run,)
    ):
        e = json.loads(raw)
        kind = e["kind"]
        if kind == "registration_cost":
            earlier, old_pose = (fixes, pose_at) if prev_frame == key else ({}, None)
            pose_at, key = pose, frame
            fixes = {}
            held.clear()
        elif kind == "sfm_conflict":
            earlier = {}
        elif kind == "map_registered" and e.get("odometry_gap"):
            held.add(e["reference"])
        elif (
            kind == "map_registered"
            and e.get("source") == "COLMAP"
            and e.get("odometry_gap") == 0
        ):
            fixes[e["reference"]] = Transform(**e["transform"])
        elif kind == "step":
            goal = e.get("goal") if e.get("skill") == "navigate_to_landmark" else None
            answer = watch = None
            fixes, earlier = {}, {}
            target = GoalEstimate()
        elif kind == "spatial_hint" and goal:
            target.observe((e["step"], goal), e)
        elif kind == "cloud":
            answer = e.get("answer") or {}
        elif kind == "segment":
            if (
                goal
                and answer
                and pose
                and answer.get("target_visible")
                and answer.get("target_consistent")
                and answer.get("action") == "navigate"
                and not e.get("guide")
                and e.get("step") not in seen
                and e.get("task") == "vlnce"
            ):
                maps = (
                    turn_fixes(
                        {k: v for k, v in earlier.items() if k not in held},
                        fixes,
                        old_pose,
                        pose,
                    )
                    if old_pose
                    else fixes
                )
                watch = approach(db, site, goal, pose, answer.get("target_x"), maps)
                if not watch:
                    watch = target.watch(
                        (e["step"], goal), pose, answer.get("target_x")
                    )
            answer = None
        elif kind == "segment_end":
            watch = None
        elif kind == "frame" and e.get("pose"):
            prev_frame, frame = frame, e["key"]
            pose = Pose(**e["pose"])
            if watch and watch.update(pose):
                import math

                yield dict(
                    step=e["step"] + 1,
                    frame=e["key"],
                    review_only=watch.review_only,
                    degrees=round(math.degrees(watch.angle(pose)), 1),
                    distance_m=round(watch.distance(pose), 2),
                )
                seen.add(e["step"])
                watch = None


def return_candidates(db, run):
    """Only the recorded prefix available at the first return boundary.
    This comparison does not simulate motion or assert a route is clear.
    """
    points = []
    text = ""
    for (data,) in db.execute(
        "SELECT data FROM run_events WHERE run=? ORDER BY id", (run,)
    ):
        event = json.loads(data)
        if event["kind"] == "start":
            text = event.get("text", "")
        elif event["kind"] == "frame" and event.get("pose"):
            points.append(event["key"])
        elif event["kind"] == "step" and event.get("skill") == "return_to_start":
            break
    else:
        return
    if not points:
        return
    ids = set(points)
    path = [
        Mark(k, Pose(x, y, a), n)
        for k, x, y, a, n in db.execute(
            "SELECT id,x,y,yaw,node FROM route_frames WHERE run=? ORDER BY id DESC",
            (run,),
        )
        if k in ids
    ]
    if len(path) < 2 or not path[-1].node or not path[0].node:
        return
    from route_grid import GridGuide, build_grid
    from spatial import retrace, smooth_corridor

    # No historical maps, labels or later frames are used to score the prefix.
    grid = None if retrace(text) else build_grid(db, None, run, path, ())
    guide = grid and GridGuide.make(grid, path[0], path[-1])

    short = smooth_corridor(simplify_return(path, text), text)
    return dict(
        recorded_m=round(path_length(path), 2),
        gaps=[
            [a.id, b.id, round(a.pose.distance(b.pose), 2)]
            for a, b in zip(path, path[1:])
            if a.pose.distance(b.pose) > 1.35
        ],
        grid_candidate_m=round(path_length(guide.path), 2) if guide else None,
        candidate_m=round(path_length(short), 2),
        direct_m=round(path[0].pose.distance(path[-1].pose), 2),
        frames=[m.id for m in short],
    )


def anchors(db):
    """Chronological diagnostic with no current-frame leakage. IDs are noisy labels."""
    counts = dict(same=0, other=0, abstain=0, not_in_candidates=0)
    last = {}
    with closing(sqlite3.connect(":memory:")) as scratch:
        spatial = SpatialMap(scratch)
        for (
            site,
            run,
            key,
            node,
            jpeg,
        ) in db.execute("""SELECT site,run,id,node,jpeg FROM route_frames
            WHERE node IS NOT NULL AND event IN ('start','place','passage') ORDER BY id"""):
            if (site, node) in last and last[site, node] != run:
                candidates = spatial.candidates(site)
                if node in candidates:
                    match = spatial.locate(site, jpeg, candidates)
                    counts[
                        "same"
                        if node == match
                        else "abstain"
                        if match is None
                        else "other"
                    ] += 1
                else:
                    counts["not_in_candidates"] += 1
            spatial.index(site, run, key, node, jpeg)
            last[site, node] = run
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", nargs="?", default="")
    cli.add_argument(
        "--db",
        type=Path,
        default=Path(__file__).resolve().parent / ".runtime" / "places.db",
    )
    cli.add_argument(
        "--anchors",
        action="store_true",
        help="Compare historical anchors across all archived runs",
    )
    args = cli.parse_args()
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        runs = [
            r
            for (r,) in db.execute(
                "SELECT run FROM run_events GROUP BY run ORDER BY max(id) DESC"
            )
            if r.startswith(args.prefix)
        ]
        if not runs or (args.prefix and len(runs) != 1):
            cli.error("找不到记录或任务编号不唯一")
        events = (
            json.loads(d)
            for (d,) in db.execute(
                "SELECT data FROM run_events WHERE run=? ORDER BY id", (runs[0],)
            )
        )
        report = dict(
            run=runs[0],
            **analyze(events),
            return_prefix=return_candidates(db, runs[0]),
            approach_reviews_on_recorded_frames=list(approach_boundaries(db, runs[0])),
            growth_reviews_on_recorded_rgb=list(growth_boundaries(db, runs[0])),
        )
        if args.anchors:
            report["all_archive_anchors"] = anchors(db)
            row = db.execute(
                "SELECT site FROM route_frames WHERE run=? LIMIT 1", (runs[0],)
            ).fetchone()
            if row:
                samples, history = SpatialMap.sequences(db, row[0], runs[0])
                report["aligned_sequences"] = {
                    key: dict(pairs=pairs, transform=vars(t))
                    for key, (t, pairs) in match_sequences(samples, history).items()
                }
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
