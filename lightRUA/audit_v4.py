"""Read-only, event-time accounting. Never replay a past task on a future map."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import statistics


def metrics(events):
    counts = Counter(moving=0, cloud_ms=0, cloud_cancel=0, cloud_error=0)
    waiting = None
    suggestion = executed = None
    observations = {}
    grid_stages = {}
    visibility = {}
    for e in events:
        k = e["kind"]
        owner = e.get("step"), e.get("goal_epoch"), e.get("goal_generation")
        if k == "cloud":
            suggestion = None
            # A change in evidence does not imply a change in action or causality.
            answer = e.get("answer") or {}
            tool = e.get("tool")
            scope = owner, tool
            value = None
            if tool == "inspect_endpoint":
                value = answer.get("near_same", answer.get("same_visible"))
            elif tool == "observe" and isinstance(answer.get("target_visible"), bool):
                value = answer["target_visible"] and answer.get(
                    "target_consistent", True
                )
            if isinstance(value, bool) and not e.get("error"):
                prior = observations.get(scope)
                if e.get("effort") == "high":
                    label = (
                        "without_prior"
                        if prior is None
                        else "no_positive"
                        if not value
                        else "repeated_positive"
                        if prior
                        else "positive_transition"
                    )
                    counts["high_" + label] += 1
                observations[scope] = value
            if e.get("effort") == "high":
                counts["high_ms"] += e.get("ms", 0)
                counts["high_calls"] += 1
                pref = (e.get("answer") or {}).get("view_preference")
                if pref in ("scan_left", "scan_right"):
                    suggestion = (owner, pref)
        elif k == "replan":
            executed = None
            if suggestion == (owner, e.get("strategy")):
                counts["suggested_executed"] += 1
                executed = suggestion
            suggestion = None
        elif k == "recovery_evidence":
            if (
                executed == (owner, e.get("strategy"))
                and e.get("effect") == "reacquired"
            ):
                counts["suggested_reacquired"] += 1
            executed = None
        elif k in ("finish", "verified", "subgoal"):
            executed = suggestion = None
        if e.get("path_id"):
            ref = (e.get("step"), e.get("goal_generation"), e["path_id"])
            stage = grid_stages.get(ref)
            if k == "grid_candidate" and stage is None:
                grid_stages[ref] = "candidate"
            elif k == "grid_route" and stage == "candidate":
                grid_stages[ref] = "selected"
                counts["grid_paths_selected"] += 1
            elif k == "route_applied" and stage == "selected":
                grid_stages[ref] = "active"
            elif k == "request" and stage == "active" and any(e.get("speed", ())[:2]):
                grid_stages[ref] = "commanded"
                counts["grid_paths_commanded"] += 1
        if k == "prediction" and "stamp" in e:
            pr = e.get("prediction") or {}
            visibility[e["stamp"]] = (
                "hidden"
                if pr.get("visible") is False
                else "pixel"
                if pr.get("opos")
                else "unlocated"
            )
        if k == "progress_check":
            counts["model_" + visibility.get(e.get("stamp"), "not_logged")] += 1
            counts["progress_checks"] += 1
            counts["state_" + e["state"]] += 1
            if e.get("distance_m") is None:
                counts["range_missing"] += 1
                counts["missing_" + e.get("range_evidence", "not_logged")] += 1
            else:
                counts["range_" + (e.get("range_source") or "not_logged")] += 1
            counts["coverage_repeat"] += int(bool(e.get("overlap")))
            counts["search_" + e.get("search_gate", "not_logged")] += 1
        if k == "world_observation":
            counts[
                "detector_"
                + (e.get("detector_reason") or e.get("detection_state") or "not_logged")
            ] += 1
        if k == "detector_bound":
            counts["detector_bound"] += 1
        if k == "skill_proposal":
            counts["skill_probes"] += 1
            counts["skill_ready"] += int(bool(e.get("available")))
        if k == "recovery_rank":

            def first_allowed(names):
                return next((s for s in names if s in e["allowed"]), None)

            counts["ranked"] += 1
            counts["ranking_changed"] += int(
                first_allowed(e["before"]) != first_allowed(e["ranked"])
            )
        if k in ("survey_direction", "scan_prior", "look_plan"):
            counts[k + "_" + e.get("source", "unknown")] += 1
        if k == "replan":
            counts["attempt_" + e["strategy"]] += 1
        if k == "approach_pace":
            counts["approach_pace"] += 1
        if k == "preparation_use":
            counts["prepare_" + e["state"]] += 1
        if k == "request" and any(e.get("speed", ())) and e.get("path_id"):
            counts["tracked_path_requests"] += 1
        if k == "request" and any(e.get("speed", ())):
            counts["moving"] = 1
        if k in (
            "cloud_start",
            "cloud_cancel",
            "feedback_fault",
            "prediction",
            "reference_rejected",
            "replan_result",
            "verified",
            "background_hit",
            "execution_report",
            "observation_reused",
        ):
            counts[k] += 1
        if k == "cloud":
            counts["cloud_ms"] += e.get("ms", 0)
            if e.get("effort") in ("low", "none"):
                prefix = e["effort"]
                counts[prefix + "_calls"] += 1
                counts[prefix + "_ms"] += e.get("ms", 0)
                for metric in ("input_tokens", "output_tokens", "reasoning_tokens"):
                    value = (e.get("usage") or {}).get(metric)
                    if type(value) is int:
                        counts[prefix + "_" + metric] += value
            counts["cloud_error"] += int(bool(e.get("error")))
            counts[e.get("tool", "other")] += 1
        if k == "grid_candidate":
            counts["grids"] += 1
            counts["with_sources"] += int(bool(e.get("sources")))
        if k == "dense_layer":
            counts["layer_" + e["reason"]] += 1
        if k in ("dense_path", "dense_traversal"):
            counts[k] += int(bool(e.get("new_cells")))
        if k == "recovery_evidence":
            counts["recovery_" + e["effect"]] += 1
        if k in ("progress_review", "route_prior", "decision_prepared"):
            counts[k] += 1
        owner = e.get("step"), e.get("goal_epoch")
        if waiting is not None and k in ("subgoal", "replan_result", "verified"):
            if owner != waiting:
                counts["unresolved_after"] += 1
                waiting = None
        if k == "replan_result":
            counts["retry"] += int(waiting is not None)
            waiting = owner if e.get("success", False) else None
        if k in ("verified", "finish"):
            if waiting:
                counts[k + "_after"] += 1
            waiting = None
        if k == "finish":
            msg = e.get("message", "")
            counts["stopped"] += int("已停止" in msg or "暂停" in msg)
    return dict(counts)


def compare_evidence(events):
    """Counterfactual reference checks on then-available cloud answers only."""
    from navigation import landmark_reference, reference_conflict

    totals = Counter(checked=0, conflicts=0, arrival_conflicts=0)
    goals = {}
    for event in events:
        step = event.get("step")
        if event["kind"] in ("subgoal", "step"):
            goals[step] = event.get("goal") or ""
        if event["kind"] != "cloud" or event.get("tool") != "observe":
            continue
        goal = goals.get(step, "")
        answer = event.get("answer") or {}
        if (
            not landmark_reference(goal)
            or not answer.get("target_visible")
            or answer.get("action") not in ("arrived", "navigate")
        ):
            continue
        totals["checked"] += 1
        if reference_conflict(goal, dict(answer, semantic=True)):
            totals["conflicts"] += 1
            totals["arrival_conflicts"] += int(answer["action"] == "arrived")
    return dict(totals)


def timing(events):
    """Union of observed call intervals without nonzero commands. Does not prove stationary."""
    calls = {}
    spans = []
    issued = 0
    ages = []
    for event in events:
        k = event["kind"]
        t = event.get("t")
        cid = event.get("call_id")
        if k == "request" and any(event.get("speed", ())):
            issued += 1
            frame = event.get("frame")
            if frame is not None and t is not None and t >= frame:
                ages.append((t - frame) * 1000)
        if k == "cloud_start" and t is not None and cid:
            calls[cid] = (t, issued)
        elif k in ("cloud", "cloud_cancel") and cid in calls:
            start, previous = calls.pop(cid)
            if previous == issued and t is not None and t > start:
                spans.append((start, t))
    end = 0.0
    elapsed = 0.0
    for a, b in sorted(spans):
        elapsed += max(0.0, b - max(a, end))
        end = max(end, b)
    return dict(
        cloud_no_request_ms=round(elapsed * 1000),
        frame_age_p95_ms=round(sorted(ages)[int(0.95 * (len(ages) - 1))], 1)
        if ages
        else None,
    )


def reasoning_comparison(rows):
    """Compare configured policies, not easy calls against difficult calls."""
    trials = defaultdict(lambda: defaultdict(list))
    unreviewed = 0
    for site, events, label in rows:
        if not events or events[0]["kind"] != "start" or events[-1]["kind"] != "finish":
            continue
        event = events[0]
        policy = event.get("reasoning_policy")
        model = event.get("model")
        if not model or policy not in ("adaptive", "none") or not event.get("text"):
            continue
        if any(
            e.get("model", model) != model
            or e.get("reasoning_policy", policy) != policy
            for e in events
        ):
            continue
        if (
            label.get("outcome") not in ("success", "failed", "aborted")
            or label.get("setting") in (None, "unknown")
            or label.get("task") in (None, "unknown")
            or label.get("collision") is None
            or label.get("interventions") is None
        ):
            unreviewed += 1
            continue
        key = site, model, event["text"].strip(), label["task"], label["setting"]
        trials[key][policy].append((label, metrics(events)))

    def stats(items):
        return dict(
            reviewed=len(items),
            clean_success=sum(
                label["outcome"] == "success"
                and label["collision"] is False
                and label["interventions"] == 0
                and not label.get("corrections")
                for label, _ in items
            ),
            collision=sum(bool(label["collision"]) for label, _ in items),
            interventions=sum(label["interventions"] for label, _ in items),
            median_cloud_ms=statistics.median(m["cloud_ms"] for _, m in items),
            low_calls=sum(m.get("low_calls", 0) for _, m in items),
            reasoning_tokens=sum(m.get("low_reasoning_tokens", 0) for _, m in items)
            if any("low_reasoning_tokens" in m for _, m in items)
            else None,
            errors=sum(m["cloud_error"] for _, m in items),
            cancelled=sum(m["cloud_cancel"] for _, m in items),
        )

    groups = [
        dict(
            site=site,
            model=model,
            instruction=text,
            task=task,
            setting=setting,
            none=stats(pair["none"]),
            adaptive=stats(pair["adaptive"]),
        )
        for (site, model, text, task, setting), pair in trials.items()
        if len(pair) == 2
    ]
    return dict(
        paired_groups=len(groups),
        groups=groups,
        unpaired_groups=len(trials) - len(groups),
        unreviewed=unreviewed,
    )


def trial_samples(root, events):
    import re

    for name in {e.get("trial") for e in events if e["kind"] == "request"}:
        if not name or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            continue
        path = root / (name + ".json")
        if path.is_file():
            yield from json.loads(path.read_text()).get("samples", ())


def replay_search(events, samples):
    """Frozen inputs only. No new observations after a counterfactual action.
    Report opportunities on the original trace, never predicted success.
    """
    import bisect
    import harness
    from trail import Pose

    samples = sorted(samples, key=lambda row: row["t"])
    times = [p["t"] for p in samples]
    hist = harness.RecoveryHistory()
    monitor = harness.Monitor()
    watch = harness.SearchProgress()
    pred = {}
    counts = Counter()
    suggested = False
    previous = []
    for e in events:
        kind = e["kind"]
        if kind == "segment":
            monitor = harness.Monitor()
            watch = harness.SearchProgress()
            suggested = False
            pred.clear()
        if kind == "prediction":
            pred[e["stamp"]] = e["prediction"]
        owner = e.get("step"), e.get("goal_epoch"), e.get("goal_generation")
        if kind == "recovery_evidence" and e.get("origin"):
            pose = Pose.from_row(e["origin"])
            if e["strategy"] == "restart_leg":
                attempts = [p for k, p in previous if k == owner]
                counts["restarts"] += 1
                counts["restarts_with_fewer_than_three_local_attempts"] += int(
                    sum(p.distance(pose) < 0.55 for p in attempts) < 3
                )
            previous.append((owner, pose))
        if kind != "progress_check":
            continue
        t = e["stamp"]
        raw = e.get("pose")
        if not raw:
            j = bisect.bisect_left(times, t)
            p = min(
                samples[max(0, j - 1) : j + 1],
                key=lambda row: abs(row["t"] - t),
                default=None,
            )
            if p is None or abs(p["t"] - t) > 0.15:
                counts["missing_pose"] += 1
                continue
            raw = p
        pose = Pose.from_row(raw)
        counts["paired"] += 1
        overlap = hist.survey(owner, pose, t)
        counts["repeated_area_heading"] += int(overlap)
        pr = pred.get(t)
        if pr is None:
            counts["no_prediction"] += 1
            continue
        pt = pr.get("opos") if pr.get("visible") is not False else None
        visible = bool(pr.get("visible") or pt)
        counts["model_not_visible"] += int(not visible)
        counts["model_pixel"] += int(bool(pt))
        row = monitor.observe(owner, t, pose, e["requested_mps"], None, pt)
        if row:
            counts["pixel_only_ranges"] += int(row["distance_m"] is not None)
            counts["recent_bearing"] += int(
                monitor.direction(owner, t, pose) is not None
            )
        if not suggested and watch.update(
            t, pose, visible or bool(e.get("tracked_height")), overlap=overlap
        ):
            counts["segments_" + watch.evidence["reason"]] += 1
            suggested = True
    return counts


def audit(path, day, *, compare=False, replay=False):
    samples = []
    rows, total = {}, Counter()
    opportunities = Counter()
    with closing(
        sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for site, run in db.execute(
            """SELECT site,run FROM run_events GROUP BY site,run
                HAVING substr(min(json_extract(data,'$.at')),1,10)=? ORDER BY min(id)""",
            (day,),
        ):
            events = db.execute(
                "SELECT data FROM run_events WHERE site=? AND run=? ORDER BY id",
                (site, run),
            )
            records = [json.loads(v) for (v,) in events]
            row = metrics(records)
            row.update(compare_evidence(records))
            if row["moving"]:
                total.update(row)
                if replay:
                    result = replay_search(
                        records, trial_samples(Path(path).parent / "trials", records)
                    )
                    opportunities.update(result)
                    row["offline_search"] = dict(result)
            row.update(timing(records))
            label = db.execute(
                "SELECT data FROM assessments WHERE site=? AND run=?", (site, run)
            ).fetchone()
            if compare:
                samples.append((site, records, json.loads(label[0]) if label else {}))
            rows[run[:12]] = dict(
                row, field=json.loads(label[0])["outcome"] if label else "unknown"
            )
    if compare:
        return reasoning_comparison(samples)
    waits = [row["cloud_no_request_ms"] for row in rows.values() if row["moving"]]
    return dict(
        day=day,
        cloud_no_request_median_ms=statistics.median(waits) if waits else None,
        without_motion=len(rows) - total["moving"],
        moving_totals=total,
        **({"offline_search": dict(opportunities)} if replay else {}),
        runs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", required=True)
    parser.add_argument("--db", default=".runtime/places.db")
    parser.add_argument(
        "--reasoning",
        action="store_true",
        help="同场地、指令、任务类型、起点条件、模型分组对照思考策略",
    )
    parser.add_argument(
        "--replay-search",
        action="store_true",
        help="离线估算原轨迹可用证据，按段统计首次搜索调整候选",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.db, args.day, compare=args.reasoning, replay=args.replay_search),
            ensure_ascii=False,
            indent=2,
        )
    )
