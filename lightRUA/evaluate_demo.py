"""Offline, group by full hardware run. Never write a policy into the console."""

import json
import math
import re
from odometry import wrap
from route_memory import key
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np


def same_station(a, b):
    # Secondary check on an ordered set of stops. Text alone never registers a route.
    a, b = key(a), key(b)
    if a == b and a:
        return True
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    for pattern in (r"[红橙黄绿蓝紫黑白灰]色", r"[左右]侧"):
        x, y = re.findall(pattern, a), re.findall(pattern, b)
        if x and y and x != y:
            return False

    # Sharing a directional phrase or the same background is insufficient.
    def subject(text):
        return re.sub(
            r"^(?:[左右]?(?:前|后)方|[左右]侧|正前面|[左右]边)(?:的)?", "", text
        )

    a, b = subject(a), subject(b)
    return any(
        len(name) >= 3 and (name in other or name[-3:] == other[-3:])
        for name, other in ((a, b), (b, a))
    )


def align_demo(poses, indices, marks):
    """Rigid least squares in SE(2). No scale change or endpoint warping."""
    points = np.array([[o["x"], o["y"]] for o in poses], dtype=float)
    expected = np.array([[m.pose.x, m.pose.y] for m in marks])
    if not np.isfinite(points).all() or not np.isfinite(expected).all():
        return
    src = points[indices]
    if np.linalg.norm(src[0] - src[-1]) > 0.55 or np.linalg.norm(src[-2] - src[-1]) < 2:
        return
    u, _, v = np.linalg.svd((src - src.mean(0)).T @ (expected - expected.mean(0)))
    rot = u @ v
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ v
    projected = (points - src.mean(0)) @ rot + expected.mean(0)
    angle = math.atan2(rot[0, 1], rot[0, 0])
    if any(
        abs(wrap(poses[i]["yaw"] + angle - marks[0].pose.yaw)) > math.radians(20)
        for i in (0, indices[-1])
    ):
        return

    def accept(xy, stations, yaw):
        errors = np.linalg.norm(xy[stations] - expected, axis=1)
        if max(errors) > 0.75 or max(errors[0], errors[-2], errors[-1]) > 0.40:
            return
        if any(
            abs(wrap(poses[i]["yaw"] + yaw - marks[0].pose.yaw)) > math.radians(20)
            for i in (0, stations[-1])
        ):
            return
        return xy[stations[-2] : stations[-1] + 1].tolist(), float(max(errors))

    hit = accept(projected, indices, angle)
    if hit:
        return hit

    # A stop annotation can precede the operator's in-place pivot. Fit
    # only the actual departure from that same small neighbourhood. Never
    # search later parts of the demonstration for a convenient crossing.
    start, end = indices[-2:]
    target = expected[-1] - expected[-2]
    if np.linalg.norm(target) < 2:
        return
    best = None
    for i in range(start + 1, end):
        if math.dist(points[i], points[start]) > 0.20:
            break
        if abs(wrap(poses[i]["yaw"] - poses[start]["yaw"])) < math.radians(45):
            continue
        delta = points[end] - points[i]
        residual = abs(math.hypot(*delta) - math.hypot(*target))
        if best is None or residual < best[0]:
            best = residual, i, delta
    if not best or best[0] > 0.80:
        return
    _, i, delta = best
    yaw = wrap(math.atan2(*target[::-1]) - math.atan2(*delta[::-1]))
    if abs(wrap(yaw - angle)) > math.radians(5):
        return
    a, b = math.cos(yaw), math.sin(yaw)
    fitted = (points - points[[i, end]].mean(0)) @ np.array([[a, b], [-b, a]])
    fitted += expected[-2:].mean(0)
    return accept(fitted, [*indices[:-2], i, end], yaw)


def evaluate(x, y, groups):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import LeaveOneGroupOut

    folds = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        pred = Ridge(alpha=0.1).fit(x[train], y[train]).predict(x[test]).clip(-1, 1)
        folds.append(
            dict(
                held_out=groups[test[0]],
                train=sorted(set(groups[train])),
                n=len(test),
                mae=float(np.abs(pred - y[test]).mean()),
                baseline_mae=float(np.abs(y[train].mean(0) - y[test]).mean()),
            )
        )
    return dict(
        folds=folds,
        **{
            k: round(float(np.mean([row[k] for row in folds])), 5)
            for k in ("mae", "baseline_mae")
        },
    )


def samples(db, encoder):
    from teach_train import clips
    from teaching import stations

    for site, goal in db.execute(
        "select distinct site,goal from demo_catalog where state='complete' order by site,goal"
    ):
        legs = [[] for _ in stations(goal)]
        for run, ends in db.execute(
            "select run,ends from demo_catalog where site=? and goal=? and state='complete' order by started,run",
            (site, goal),
        ):
            for leg, seq in zip(legs, clips(db, site, run, ends)):
                # Uniform stride within each recording. Preserve terminal samples.
                for i, axes, label, moving in seq:
                    if not (label == "near" or (moving and i % 5 == 0)):
                        continue
                    img = db.execute(
                        "select jpeg from demo_frames where site=? and run=? and idx=?",
                        (site, run, i),
                    ).fetchone()[0]
                    vec = encoder.embed(img)
                    if encoder.session is None:
                        raise RuntimeError("DINOv2 不可用")
                    leg.append((vec, axes, run))
            print("encoded", run[:8], flush=True)
        for k, leg in enumerate(legs):
            if len({row[2] for row in leg}) >= 2:
                x, y, g = map(np.asarray, zip(*leg))
                yield dict(
                    site=site, goal=goal, leg=k + 1, frames=len(g), **evaluate(x, y, g)
                )


if __name__ == "__main__":
    import argparse

    from local_vision import Retriever

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    path = Path(".runtime/places.db").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        report = list(samples(db, Retriever()))
    with args.out.open("x") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False)
    for row in report:
        print(
            row["goal"],
            row["leg"],
            row["frames"],
            len(row["folds"]),
            row["mae"],
            row["baseline_mae"],
        )
