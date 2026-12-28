"""Count cloud decisions at real navigation stops. No camera, credentials or API needed."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
from navigation import departure_twist


def review_stats(events):
    """A change in verdict measures inconsistency, not which answer was correct."""
    result = Counter()
    group = None
    for e in events:
        kind = e["kind"]
        if kind == "near_brake":
            group = []
            step = e["step"]
        elif group is not None and (
            kind in ("request", "segment", "finish") or e.get("step") != step
        ):
            group = None
        if kind == "departure_conflict" and e.get("rejected"):
            twist = departure_twist(e["rejected"])
            result[
                "translation_conflicts" if any(twist[:2]) else "pivot_conflicts"
            ] += 1
        if kind == "endpoint_policy":
            result["policy_" + e["source"]] += 1
        if kind != "cloud":
            continue
        tool = e["tool"]
        result["calls"] += 1
        result["api_ms"] += e.get("ms", 0)
        result["calls_" + tool] += 1
        answer = e.get("answer") or {}
        if tool == "inspect_endpoint" and "same_visible" in answer:
            if "proximity" not in answer:
                result["identity_only"] += 1
                continue
            result["split_observation"] += 1
            if not answer["same_visible"]:
                result["identity_unresolved"] += 1
                continue
        if group is None:
            continue
        if tool == "inspect_endpoint" and isinstance(answer.get("near_same"), bool):
            verdict = answer["near_same"]
        elif tool in ("inspect_arrival", "inspect_endpoint") and answer.get(
            "proximity"
        ) in (
            "near",
            "distant",
            "absent",
        ):
            verdict = answer["proximity"] == "near"
        else:
            continue
        if len(group) == 1:
            result["repeated"] += 1
        if group and verdict != group[0] and len(set(group)) == 1:
            result["mixed"] += 1
        group.append(verdict)
    return result


def audit(path, day):
    total = Counter()
    mixed = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        runs = db.execute(
            """SELECT run FROM run_events GROUP BY run
            HAVING substr(min(json_extract(data,'$.at')),1,10)=?
            AND max(json_extract(data,'$.kind')='request')=1 ORDER BY min(id)""",
            (day,),
        )
        for (run,) in runs:
            rows = db.execute(
                "SELECT data FROM run_events WHERE run=? ORDER BY id", (run,)
            )
            stats = review_stats(json.loads(row[0]) for row in rows)
            if stats["mixed"]:
                mixed.append(run[:8])
            total.update(stats)
            total["runs"] += 1
    return dict(day=day, totals=total, mixed_runs=mixed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".runtime/places.db"))
    parser.add_argument("--day", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    print(json.dumps(audit(args.db, args.day.isoformat()), indent=2))
