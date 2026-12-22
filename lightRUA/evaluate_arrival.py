"""Read-only, dense leave-one-trip-out evaluation and autonomous RGB replay."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from arrival import Estimate, Shadow, fit, sample
from local_vision import SHA256, Retriever


def dense(db, site, model, embed):
    # Recreate all folds from the exact trips of the stored model. No held-out
    # image or odometry enters its fold's reference bank or linear weights.
    groups = [[] for _ in model["legs"]]
    for run in model["runs"]:
        rows = []
        features = []
        for i, d, label, pic in db.execute(
            "SELECT idx,data,label,jpeg FROM demo_frames WHERE site=? AND run=? ORDER BY idx",
            (site, run),
        ):
            rows.append((i, json.loads(d), label))
            features.append(embed(pic))
        selected = sample(rows, len(groups))
        ends = [i for i, (_, _, label) in enumerate(rows) if label == "near"]
        by_id = {r[0]: f for r, f in zip(rows, features)}
        for group, seq, start, end in zip(groups, selected, [0] + ends, ends):
            train = [(by_id[idx], y, p, ref) for idx, y, p, ref in seq]
            poses = np.array(
                [
                    [d["odom"][k] for k in ("x", "y")]
                    for _, d, _ in rows[start : end + 1]
                ]
            )
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poses, axis=0), axis=1))]
            distance = np.linalg.norm(poses - poses[-1], axis=1)
            group.append((train, features[start : end + 1], arc / arc[-1], distance))
    for leg, group in zip(model["legs"], groups):
        errors = []
        flags = []
        for i, (_, features, frac, dist) in enumerate(group):
            est = Estimate(fit([g[0] for j, g in enumerate(group) if j != i]))
            results = [est.update(f) for f in features]
            errors.extend(abs(r["progress"] - p) for r, p in zip(results, frac))
            flags.append([r["near"] for r, d in zip(results, dist) if d >= 0.8])
        yield dict(
            goal=leg["goal"],
            mae=float(np.mean(errors)),
            frames=len(errors),
            early=sum(map(sum, flags)),
            negative=sum(map(len, flags)),
            trips_early=sum(map(any, flags)),
        )


def replay(db, site, run, embed):
    events = [
        json.loads(d)
        for (d,) in db.execute(
            "SELECT data FROM run_events WHERE site=? AND run=? ORDER BY id",
            (site, run),
        )
    ]
    plan = next(
        (
            e if e["kind"] == "local_plan" else e["answer"]
            for e in events
            if e["kind"] == "local_plan"
            or (e.get("tool") == "plan" and e.get("answer"))
        ),
        None,
    )
    if not plan:
        raise ValueError("记录中没有完整的任务拆解")
    model = Shadow.load(db, site, plan["steps"])
    if not model:
        raise ValueError("本场地无唯一匹配路线")
    for e in events:
        if e["kind"] != "prediction":
            continue
        row = db.execute(
            "SELECT jpeg FROM run_rgb WHERE site=? AND run=? AND stamp=?",
            (site, run, e["stamp"]),
        ).fetchone()
        if row:
            yield dict(
                at=e["at"], step=e["step"], **model.predict(e["step"], embed(row[0]))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site")
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--goal")
    arg.add_argument("--run")
    parser.add_argument("--db", type=Path, default=Path(".runtime/places.db"))
    args = parser.parse_args()
    db = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    encoder = Retriever()

    def embed(pic):
        f = encoder.embed(pic)
        if encoder.session is None:
            raise ValueError("需要 DINOv2")
        return f

    if args.run:
        rows = replay(db, args.site, args.run, embed)
    else:
        model = json.loads(
            db.execute(
                "SELECT data FROM demo_arrival WHERE site=? AND goal=?",
                (args.site, args.goal),
            ).fetchone()[0]
        )
        if model["feature_sha256"] != SHA256:
            raise ValueError("视觉模型版本不一致")
        rows = dense(db, args.site, model, embed)
    for result in rows:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
