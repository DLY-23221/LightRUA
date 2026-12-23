"""Common LightNav protocol diagnostics for the baseline and integrated client."""

import json
import math
import os
import sqlite3
import statistics
import time
from pathlib import Path


def number(n):
    return type(n) in (float, int) and math.isfinite(n)


def decode(d):
    p = d.get("pointing")
    p = p if isinstance(p, dict) else {}
    vis = d.get("visible")
    times = d.get("timings_ms")
    result = dict(
        visible=vis if type(vis) is bool else None,
        timings_ms={k: v for k, v in times.items() if number(v) and v >= 0}
        if isinstance(times, dict)
        else {},
    )
    size = p.get("frame_size")
    for name in ("apos", "opos"):
        state = p.get(name + "_state")
        px = p.get(name + "_px")
        result[name + "_state"] = (
            state
            if state
            in ("point", "rot_left", "rot_right", "wait", "stop", "not_visible")
            else "none"
        )
        result[name] = None
        if (
            state == "point"
            and not p.get(name + "_clamped")
            and (name != "opos" or vis is not False)
            and isinstance(size, list)
            and len(size) == 2
            and isinstance(px, (list, tuple))
            and len(px) == 2
            and all(number(v) and number(n) and 0 <= v < n for v, n in zip(px, size))
        ):
            result[name] = [round(1000 * v / n) for v, n in zip(px, size)]
    return result


class Sightings:
    """Short-lived angular hints only. No identity or distance from an OPOS pixel."""

    def __init__(self):
        self.last = None

    def update(self, d, stamp, yaw):
        old, self.last = self.last, None
        if yaw is None or not d.get("opos") or d.get("visible") is False:
            return
        self.last = stamp, yaw, d["opos"][1]
        if not old or not 0 < stamp - old[0] <= 1.25:
            return
        diff = math.remainder(yaw - old[1], math.tau)
        if abs(diff) < math.radians(12):
            return dict(
                yaw=round(math.remainder(yaw - diff / 2, math.tau), 5),
                dy=d["opos"][1] - old[2],
            )


class Trace:
    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = folder / f"{time.time_ns()}.jsonl"
        self.file = os.fdopen(
            os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
        )

    def __call__(self, kind, **data):
        self.file.write(
            json.dumps(dict(kind=kind, t=time.monotonic(), **data), ensure_ascii=False)
            + "\n"
        )

    def close(self):
        self.file.close()


def read(path, run=None):
    if path.suffix == ".jsonl":
        with path.open() as f:
            yield from (json.loads(line) for line in f if line.strip())
        return
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        ids = db.execute(
            "select distinct run from run_events where substr(run,1,?)=?",
            (len(run or ""), run or ""),
        ).fetchall()
        if len(ids) != 1:
            raise ValueError("请提供唯一的任务编号前缀")
        for (data,) in db.execute(
            "select data from run_events where run=? order by id", ids[0]
        ):
            yield json.loads(data)
    finally:
        db.close()


def metrics(events):
    from collections import Counter, defaultdict

    count = Counter()
    dist = defaultdict(list)
    last = {}
    cloud = 0
    for e in events:
        k = e["kind"]
        count[k] += 1
        if k in ("segment", "brake", "segment_end"):
            last.clear()
        if k == "cloud":
            cloud += e.get("ms") or 0
        if k == "prediction":
            p = e["prediction"]
            dist["inference_ms"].append(p["ms"])
            if number(e.get("age_ms")):
                dist["age_ms"].append(e["age_ms"])
            for stage, t in p.get("timings_ms", {}).items():
                dist["stage_" + stage].append(t)
            if p["stop"]:
                count["stop"] += 1
        if k in ("prediction", "request"):
            prev = last.get(k)
            if prev and e["t"] > prev["t"]:
                dist[k + "_gap_ms"].append(1000 * (e["t"] - prev["t"]))
                if k == "request":
                    dist["yaw_step_rad_s"].append(abs(e["speed"][2] - prev["speed"][2]))
            last[k] = e

    def stats(values):
        v = sorted(values)
        return dict(
            n=len(v),
            median=round(statistics.median(v), 4),
            p95=round(v[math.ceil(0.95 * len(v)) - 1], 4),
        )

    return dict(
        counts=dict(count), cloud_ms=cloud, **{k: stats(v) for k, v in dist.items()}
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("run", nargs="?")
    args = parser.parse_args()
    print(json.dumps(metrics(read(args.path, args.run)), indent=2))
