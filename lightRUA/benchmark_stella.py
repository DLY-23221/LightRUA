"""Offline CPU SLAM benchmark. Never publish a map or write to the mission DB."""

import argparse
import itertools
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / ".runtime/stella"


def sequence(db, prefix):
    matches = list(
        db.execute(
            """select distinct site,run,'run' from run_rgb where substr(run,1,?)=?""",
            (len(prefix), prefix),
        )
    )
    if not prefix or len(matches) != 1:
        raise ValueError("请指定一条有 RGB 录像的唯一任务")
    return matches[0]


def odometry(db, key):
    # Pair by exposure surrogate (camera receive time), as in mapping.py.
    ids = db.execute(
        "select distinct json_extract(data,'$.trial') from run_events where site=? and run=?",
        key[:2],
    )
    samples = []
    for (trial,) in ids:
        if trial and re.fullmatch("[a-f0-9]{32}", trial):
            source = ROOT / ".runtime/trials" / (trial + ".json")
            if source.is_file():
                samples.extend(
                    (r["t"], r) for r in json.loads(source.read_text())["samples"]
                )
    return samples


def motion_stats(stamps, valid, anchors):
    """Only score short consecutive intervals. Never bridge long stops or missing data."""
    total = tracked = 0
    prev = None
    for t, ok in zip(stamps, valid):
        row = min(anchors, key=lambda a: abs(a[0] - t), default=None)
        if not row or abs(row[0] - t) > 0.08:
            prev = None
            continue
        p = row[1]["x"], row[1]["y"]
        if prev and 0 < t - prev[0] <= 1.0:
            delta = math.dist(p, prev[1])
            total += delta
            if ok and prev[2]:
                tracked += delta
        prev = t, p, ok
    return dict(paired_m=round(total, 2), covered_m=round(tracked, 2))


def replay(db, directory, key, mode):
    rows = db.execute(
        "select stamp,jpeg from run_rgb where site=? and run=? order by stamp", key[:2]
    )
    stamps = []
    for i, (t, jpeg) in enumerate(rows):
        (directory / f"{i}.jpg").write_bytes(jpeg)
        stamps.append(str(t))
    proc = subprocess.run(
        [
            BASE / "build/replay/route_slam",
            mode,
            ROOT / "offline/stella/as2w.yaml",
            BASE / "orb_vocab.fbow",
            "map.msg",
        ],
        cwd=directory,
        input="\n".join(stamps) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        timeout=180,
        check=True,
        env=dict(
            os.environ,
            OMP_NUM_THREADS="2",
            LD_LIBRARY_PATH=str(BASE / "install/lib")
            + os.pathsep
            + os.environ.get("LD_LIBRARY_PATH", ""),
        ),
    )
    frames = [s.split() for s in proc.stdout.splitlines() if s.startswith("FRAME ")]
    if len(frames) != len(stamps):
        raise RuntimeError(proc.stdout[-400:])
    valid = [f[2] == "1" for f in frames]
    sizes = [len(list(g)) for ok, g in itertools.groupby(valid) if ok]
    count = next(
        int(s.split()[1])
        for s in proc.stdout.splitlines()
        if s.startswith("KEYFRAMES ")
    )
    return dict(
        **motion_stats(list(map(float, stamps)), valid, odometry(db, key)),
        run=key[1],
        mode=mode,
        frames=len(stamps),
        tracked=sum(valid),
        longest=max(sizes, default=0),
        keyframes=count,
        median_ms=round(statistics.median(float(f[3]) for f in frames), 2),
    )


def colmap(db, reference, query):
    import time

    from relocalize import locate, query_features

    row = db.execute(
        "select features from sfm_maps where site=? and run=?", reference[:2]
    ).fetchone()
    if not row:
        raise ValueError("此路线尚无 COLMAP 地图")
    stamps, valid, times = [], [], []
    for stamp, jpeg in db.execute(
        "select stamp,jpeg from run_rgb where site=? and run=? order by stamp",
        query[:2],
    ):
        before = time.perf_counter()
        valid.append(bool(locate(row[0], query_features(jpeg))))
        times.append((time.perf_counter() - before) * 1000)
        stamps.append(stamp)
    return dict(
        frames=len(valid),
        poses=sum(valid),
        median_ms=round(statistics.median(times), 2),
        **motion_stats(stamps, valid, odometry(db, query)),
    )


def benchmark(db, reference, target, compare=False):
    a, b = sequence(db, reference), sequence(db, target)
    if a[1] == b[1] or a[0] != b[0]:
        raise ValueError("需要同一场地的不同任务")
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        folder = Path(tmp)
        result = {"build": replay(db, folder, a, "build")}
        if (folder / "map.msg").exists():
            result["query"] = replay(db, folder, b, "query")
        if compare:
            if b[2] != "run":
                raise ValueError("对照查询需要自主任务录像")
            result["colmap"] = colmap(db, a, b)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("query")
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    db = sqlite3.connect(f"file:{ROOT}/.runtime/places.db?mode=ro", uri=True)
    print(json.dumps(benchmark(db, args.reference, args.query, args.compare)))
