"""Inspect the recorded agent chain without loading models, replaying motion or updating data."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import statistics


# Raw opportunities are kept separately from chains that actually closed.
EVENTS = frozenset(
    """
    subgoal verified orientation_verified decision_prepared skill_plan progress_check
    progress_review execution_report replan recovery_evidence recovery_rank
    map_registered grid_candidate grid_route route_applied dense_motion dense_traversal
    spatial_hint survey_direction registered_view sighting preparation_use background_hit
    scan_prior look_turn request prediction cloud front_brake flank_review flank_scan front_bend
    front_frame front_clear front_replan front_deferred route_alignment route_recovery alignment_deferred
    departure_conflict departure_shared departure_flank recovery_switch approach_switch
    skill_proposal replan_retry recovery_exhausted preparation_requested
    candidate_evidence landmark_lock endpoint_check endpoint_recovery world_observation near_brake
    execution_resolution execution_commit plan_resumed active_observation
    experience_loaded experience_unavailable observation_reused search_choice
""".split()
)
MOTION_SKILLS = {"navigate", "explore", "route_follow"}
BOUNDARIES = {
    "subgoal",
    "goal_interrupted",
    "verified",
    "resume",
    "start",
    "finish",
    "restored",
    "link_wait",
}


def frame_ages(events):
    """Elapsed time from capture to event emission. No inference about body motion."""
    ages = defaultdict(list)
    for e in events:
        if e["kind"] in {
            "progress_check",
            "world_observation",
            "candidate_evidence",
            "endpoint_check",
        }:
            end, start = e.get("t"), e.get("stamp")
            if (
                all(
                    isinstance(x, (float, int)) and math.isfinite(x)
                    for x in (end, start)
                )
                and end >= start
            ):
                ages[e["kind"]].append(end - start)
    return ages


def age_summary(ages):
    return {
        k: dict(
            samples=len(v), median=round(statistics.median(v), 3), max=round(max(v), 3)
        )
        for k, v in ages.items()
        if v
    }


def metrics(events):
    """One run in database event order. Correlations never cross a goal or odometry reset."""
    out = Counter()
    owner = selected = report = previous = attempt = route = ranking = None
    report_id = next_skill = resumed = None
    resolved = committed = False
    detail = None
    context = set()
    used = False
    started = {}
    observed = False
    brake = cleared = pending_restart = None
    for e in events:
        k = e["kind"]
        if k in EVENTS:
            out[k] += 1
        scope = (e.get("step"), e.get("goal_epoch"), e.get("goal_generation"))
        if scope != owner or k in BOUNDARIES:
            if k == "verified" and owner == scope:
                if attempt and attempt[1] in (True, "measured"):
                    out["recovery_then_verified"] += 1
                if report:
                    out["reports_then_verified"] += 1
                if "experience" in context:
                    out["experience_then_verified"] += 1
            owner = scope
            brake = cleared = pending_restart = None
            selected = report = previous = attempt = route = ranking = None
            report_id = next_skill = resumed = None
            observed = False
            started.clear()
            detail = None
            context.clear()
        if e.get("memory_id"):
            out["bound_instance_seen"] = 1
        if k == "departure_shared":
            context.add("shared_heading")
        elif k in ("segment", "segment_end", "front_brake", "departure_flank", "route_stop"):
            context.discard("shared_heading")
        if k == "front_brake":
            brake, cleared, pending_restart = e.get("stamp"), None, None
            rejected = e.get("rejected") or ()
            if len(rejected) == 3:
                out["front_brake_pivot" if not any(rejected[:2]) else "front_brake_translation"] += 1
        elif k == "front_clear" and brake is not None and e.get("stamp") == brake:
            cleared = brake
        elif k == "front_replan" and cleared is not None and e.get("trigger") == cleared:
            pending_restart, cleared = cleared, None
        elif k == "front_deferred":
            pending_restart = None
        elif k == "route_alignment":
            out["alignment_improved"] += int((e.get("gain_deg") or 0) >= 3)
            out["alignment_stalled"] += int(bool(e.get("stalled")))
        elif k == "skill_plan":
            selected = e.get("skill")
            if selected in MOTION_SKILLS:
                out["motion_plans"] += 1
        elif k == "rua_tool":
            name, uid = e.get("skill"), e.get("execution")
            if e.get("phase") == "started":
                if name == selected and name:
                    out["skill_selected_then_started"] += 1
                    selected = None
                if name in MOTION_SKILLS:
                    if name == resumed:
                        out["resumed_then_started"] += 1
                    report_id = next_skill = resumed = None
                    out["skill_started"] += 1
                    out[name + "_started"] += 1
                    if uid:
                        started[uid] = name
                    if previous == "explore":
                        out[
                            "explore_repeated"
                            if name == "explore"
                            else "explore_to_" + name
                        ] += 1
                        out["explore_observed"] += int(observed)
                    previous, observed = name, False
                    report = None
                    selected = None
            elif e.get("phase") == "finished":
                if name in MOTION_SKILLS:
                    suffix = {True: "ok", False: "failed"}.get(
                        e.get("success"), "unknown"
                    )
                    out[name + "_reported_" + suffix] += 1
                    if name == started.pop(uid, None):
                        out["skill_closed"] += 1
                        out[name + "_return_" + suffix] += 1
                if (
                    name in ("observe_scene", "inspect_detail")
                    and e.get("success") is True
                ):
                    observed = True
                    if report == "issued":
                        out["reports_followed_by_observation"] += 1
                        report = "observed"
        elif k == "execution_report":
            out["reports_" + str(e.get("status", "unlogged"))] += 1
            report_id = e.get("report_id")
            next_skill = resumed = None
            resolved = committed = False
            out["reports_with_id"] += int(bool(report_id))
            report = "issued"
            detail = None
        elif k == "endpoint_recovery":
            if report_id and report_id == e.get("report_id") and not committed:
                state = e.get("result")
                if state == "planned" or (
                    detail == "planned" and state in ("aligned", "unresolved")
                ):
                    detail = state
                    out["detail_" + state] += 1
        elif k in ("execution_resolution", "execution_commit", "plan_resumed"):
            if not report_id or report_id != e.get("report_id") or committed:
                out["unmatched_report_events"] += 1
            elif k == "execution_commit" and e.get("status") == "verified":
                out["reports_committed"] += 1
                if detail == "aligned":
                    out["detail_verified"] += 1
                committed = True
                next_skill = resumed = None
            elif k == "execution_resolution" and not resolved:
                resolved = True
                out["reports_resolved"] += 1
                out["resolution_" + str(e.get("status", "unlogged"))] += 1
                next_skill = e.get("next_skill")
                out["resolution_continuation"] += int(next_skill in MOTION_SKILLS)
            elif (
                k == "plan_resumed"
                and next_skill in MOTION_SKILLS
                and next_skill == e.get("skill", next_skill)
            ):
                out["resolution_resumed"] += 1
                resumed, next_skill = next_skill, None
            else:
                out["unmatched_report_events"] += 1
        elif k == "recovery_rank":
            ranked = e.get("ranked") or []
            before = e.get("before") or []
            has_sources = bool(e.get("scores") and e.get("source_runs"))
            changed = bool(before and ranked and before[0] != ranked[0])
            out["rank_with_history"] += int(has_sources)
            out["rank_top_changed"] += int(changed)
            ranking = (ranked[0], has_sources, changed) if ranked else None
        elif k == "replan":
            attempt = (e.get("strategy"), False)
            if ranking and ranking[0] == attempt[0]:
                out["rank_top_selected"] += 1
                out["rank_history_top_selected"] += int(ranking[1])
                out["rank_changed_top_selected"] += int(ranking[2])
            ranking = None
        elif k == "replan_result" and attempt and attempt == (e.get("strategy"), False):
            out["recovery_returned"] += 1
            ok = e.get("success") is True
            out["recovery_executed"] += int(ok)
            attempt = (attempt[0], True if ok else "failed")
        elif k == "active_observation":
            attempt = None
        elif k == "recovery_evidence":
            if e.get("source") == "active_observation":
                out["active_observation_measured"] += 1
            elif attempt and attempt == (e.get("strategy"), True):
                out["recovery_measured"] += 1
                out["recovery_" + str(e.get("effect", "unknown"))] += 1
                attempt = (attempt[0], "measured")
            elif attempt == (e.get("strategy"), "failed") and e.get("effect") == "failed":
                out["recovery_failed"] += 1
                attempt = None
            else:
                out["unmatched_effect"] += 1
        elif k == "preparation_use":
            out["prefetch_" + str(e.get("state", "unlogged"))] += 1
            if e.get("spatial") and e.get("state") == "ready":
                out["prefetch_spatial_ready"] += 1
        elif k == "map_hypotheses":
            out["map_queries"] += 1
            out["map_with_candidates"] += int(bool(e.get("accepted")))
        elif k == "experience_loaded":
            attempts = e.get("attempts")
            if isinstance(attempts, int) and attempts > 0:
                out["experience_attempts"] += attempts
                context.add("experience")
        elif k == "registered_view":
            state = e.get("state", "unlogged")
            out["view_" + str(state)] += 1
            if state == "candidate":
                context.add("candidate")
            else:
                if state == "used" and "candidate" in context:
                    out["view_candidate_used"] += 1
                context.discard("candidate")
        elif k == "search_choice":
            out["search_source_" + str(e.get("source", "unlogged"))] += 1
            degrees = e.get("degrees")
            if isinstance(degrees, (float, int)) and math.isfinite(degrees):
                out["search_turn_nonzero"] += int(degrees != 0)
                out["search_abs_degrees"] += abs(degrees)
            context.update(("search_request", "search_observation"))
        elif k == "look_turn":
            out["look_" + str(e.get("source", "unlogged"))] += 1
        elif k == "spatial_hint":
            out["hint_" + str(e.get("source", "unlogged"))] += 1
            out["hint_instance"] += int(bool(e.get("object_id")))
        elif k == "route_applied":
            route = e.get("path_id")
            out["route_" + str(e.get("planner", "unlogged"))] += 1
            out["route_with_id"] += int(bool(route))
            used = False
        elif k in ("segment_end", "segment", "route_stop"):
            route = None
        elif k == "request":
            speed = e.get("speed") or ()
            if any(speed):
                if e.get("local_tracking"):
                    out["local_tracking"] += 1
                if (e.get("gap_ms") or 0) > 0:
                    out["control_gaps"] += 1
                    out["control_gap_ms"] += e["gap_ms"]
                out["moving"] = 1
                if pending_restart is not None:
                    out["front_then_requested"] += 1
                    pending_restart = None
                if "search_request" in context:
                    out["search_then_requested"] += 1
                    context.remove("search_request")
            if any(speed[:2]):
                if "shared_heading" in context:
                    out["shared_then_requested"] += 1
                    context.remove("shared_heading")
                out["translations"] += 1
                if route and route == e.get("path_id"):
                    out["matched_path_translations"] += 1
                    if not used:
                        out["route_translated"] += 1
                        used = True
        elif k == "progress_check":
            out["progress_uncertain"] += int(e.get("state") == "uncertain")
            out["range_reported"] += int(e.get("distance_m") is not None)
            out["target_tracked"] += int(e.get("tracked") is True)
        elif k == "candidate_evidence":
            out["candidate_with_options"] += int(bool(e.get("options")))
            out["candidate_with_best"] += int(e.get("best") is not None)
            if "search_observation" in context:
                out["search_then_observed"] += 1
                out["search_then_candidate"] += int(e.get("best") is not None)
                context.remove("search_observation")
                context.discard("search_request")
        elif k == "endpoint_check":
            out["endpoint_near_same"] += int(e.get("near_same") is True)
            if e.get("identity") is True and e.get("distance") in (
                "distant",
                "uncertain",
            ):
                out["endpoint_visible_without_range"] += 1
        elif k == "world_observation":
            reason = e.get("detector_reason") or e.get("detection_state")
            if reason:
                out["detector_logged"] += 1
                out["detector_" + str(reason)] += 1
    out["skill_unclosed"] = out["skill_started"] - out["skill_closed"]
    out["recovery_no_effect_record"] = (
        out["recovery_executed"] - out["recovery_measured"]
    )
    return out


def outcome(events, label):
    """Keep agent verdict, human assessment and missing evidence distinct."""
    status = None
    for e in events:
        if e["kind"] in ("start", "restore", "restored", "resume", "rua_started"):
            status = None
        elif e["kind"] == "rua_finished":
            status = e.get("task_success")
    field = label.get("outcome")
    return dict(
        agent_completed=int(status is True),
        agent_verdict_missing=int(status is None),
        field_success=int(field == "success"),
        field_failed=int(field == "failed"),
        field_aborted=int(field == "aborted"),
        field_unlabelled=int(field not in ("success", "failed", "aborted")),
        completion_disputed=int(status is True and field == "failed"),
        collision_recorded=int(label.get("collision") is True),
        collision_unknown=int(label.get("collision") is None),
        clean_success=int(
            field == "success"
            and label.get("collision") is False
            and label.get("interventions") == 0
            and not label.get("corrections")
        ),
    )


def read(path, *, site=None, build=None, day=None):
    """Snapshot of one read transaction. Never read mutable map state into a historical score."""
    groups = defaultdict(Counter)
    ages = defaultdict(lambda: defaultdict(list))
    total = Counter(runs=0, moving=0, completion_disputed=0)
    runs = []
    with closing(
        sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("PRAGMA query_only=on")
        db.execute("BEGIN")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        names = db.execute(
            """SELECT site,run FROM run_events
            WHERE (? IS NULL OR site=?) GROUP BY site,run ORDER BY min(id)""",
            (site, site),
        ).fetchall()
        for location, run in names:
            rows = db.execute(
                "SELECT data FROM run_events WHERE site=? AND run=? ORDER BY id",
                (location, run),
            )
            first = next(rows)
            start = json.loads(first[0])
            date = (start.get("at") or "unknown")[:10]
            version = start.get("build_id")
            if (day and date != day) or (build and version != build):
                continue
            es = [start]
            es.extend(json.loads(r[0]) for r in rows)
            key = (location, date, version)
            group = groups[key]
            m = metrics(es)
            counts = Counter(runs=1, missing_build=int(not version), moving=0)
            samples = {}
            if m["moving"]:
                samples = frame_ages(es)
                for event, elapsed in samples.items():
                    ages[key][event].extend(elapsed)
                entry = None
                if "assessments" in tables:
                    entry = db.execute(
                        "SELECT data FROM assessments WHERE site=? AND run=?",
                        (location, run),
                    ).fetchone()
                m.update(outcome(es, json.loads(entry[0]) if entry else {}))
                m["moving_without_progress"] = int(not m["progress_check"])
                m["moving_without_skill_plan"] = int(not m["skill_plan"])
                m["moving_without_recovery_effect"] = int(not m["recovery_evidence"])
                m["moving_without_path_id"] = int(not m["route_with_id"])
                counts.update(m)
            group.update(counts)
            total.update(counts)
            runs.append(
                dict(
                    site=location,
                    start=start.get("at"),
                    run=run,
                    build=version,
                    counts=dict(counts),
                    capture_to_event_s=age_summary(samples),
                )
            )
        # Present-day inventory is descriptive only; it cannot prove any historical hit.
        inventory = []
        fields = {r[1] for r in db.execute("PRAGMA table_info(trusted_visits)")}
        if {"site", "position", "observer", "approach", "object_id"} <= fields:
            for row in db.execute(
                """SELECT site,count(*),count(DISTINCT object_id),
                count(*) filter (where json_type(position)='array'),
                count(*) filter (where json_type(observer)='array'),
                count(*) filter (where json_type(approach)='array') FROM trusted_visits
                WHERE (? IS NULL OR site=?) GROUP BY site""",
                (site, site),
            ):
                inventory.append(
                    dict(
                        zip(
                            (
                                "site",
                                "visits",
                                "instances",
                                "position",
                                "observer",
                                "approach",
                            ),
                            row,
                        )
                    )
                )
    return dict(
        summary=dict(total),
        groups=[
            dict(
                site=s,
                day=d,
                build=v,
                counts=dict(c),
                capture_to_event_s=age_summary(ages[(s, d, v)]),
            )
            for (s, d, v), c in groups.items()
        ],
        runs=runs,
        current_inventory=inventory,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--db",
        type=Path,
        default=Path(__file__).resolve().parent / ".runtime/places.db",
    )
    p.add_argument("--site")
    p.add_argument("--build")
    p.add_argument("--day")
    p.add_argument("--runs", action="store_true")
    a = p.parse_args()
    report = read(a.db, site=a.site, day=a.day, build=a.build)
    if not a.runs:
        report.pop("runs")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
