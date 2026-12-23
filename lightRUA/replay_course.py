"""Counterfactual steering only. Same VLN predictions, sample times and body poses."""

import argparse
import json
import math
import re
from bisect import bisect_right
from pathlib import Path
from course import ContinuousCourse, LocalCourse
from navtrace import read
from trail import Pose


def compare(events, trials):
    stamps = {k: [r["t"] for r in rows] for k, rows in trials.items()}

    def at(trial, t):
        ts = stamps.get(trial, [])
        i = bisect_right(ts, t) - 1
        if i >= 0 and t - ts[i] <= 0.15:
            return trials[trial][i]

    models = LocalCourse, ContinuousCourse
    changes = [[], []]
    paired = unmatched = 0
    last = None
    pred = None
    active = None
    for e in events:
        if e["kind"] in ("segment", "brake", "segment_end"):
            pred = last = active = None
        if e["kind"] == "prediction":
            pred = e
        if e["kind"] != "request":
            continue
        trial = e["trial"]
        t = e["t"]
        row = at(trial, t)
        if (
            not row
            or not pred
            or e["frame"] != pred["stamp"]
            or not pred["prediction"].get("waypoints")
            or pred["prediction"]["stop"]
        ):
            unmatched += 1
            last = active = None
            continue
        if not last or last[0] != trial or t - last[1] > 0.65:
            models_now = [m() for m in models]
            last = active = None
        if not e["controller"]:
            active = pred
            data = dict(pred["prediction"])
            capture = at(trial, e["frame"])
            if capture:
                data["capture_pose"] = Pose.from_row(capture)
        if active is not pred:
            continue
        commands = [m.command(data, row) for m in models_now]
        if None in commands:
            last = active = None
            continue
        paired += 1
        if last:
            for values, prior, new in zip(changes, last[2], commands):
                values.append(abs(prior[2] - new[2]))
        last = trial, t, commands

    def summary(values):
        if not values:
            return None
        return dict(
            p95=round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 4),
            total=round(sum(values), 4),
            jumps_over_03=sum(v > 0.3 for v in values),
        )

    return dict(
        paired=paired,
        unmatched=unmatched,
        transitions=len(changes[0]),
        baseline=summary(changes[0]),
        updated=summary(changes[1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--root", type=Path, default=Path(".runtime"))
    args = parser.parse_args()
    events = list(read(args.root / "places.db", args.run))
    trials = {}
    for trial in {e.get("trial") for e in events if e["kind"] == "request"}:
        if not trial or not re.fullmatch("[a-f0-9]{32}", trial):
            continue
        file = args.root / "trials" / (trial + ".json")
        if file.exists():
            data = json.loads(file.read_text())
            if any(
                c.get("run", "").startswith(args.run)
                for c in data.get("nav_commands", [])
            ):
                trials[trial] = data["samples"]
    print(json.dumps(compare(events, trials), indent=2))
