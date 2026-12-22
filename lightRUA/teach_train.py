"""Offline, per-site and per-goal visual behavior cloning. Never loaded by the driver."""

import json
import sqlite3
import sys
from collections import Counter

import numpy as np

import arrival
from teaching import stations

STATES = ("visible", "near", "passed", "other")
AXES = ("lx", "ly", "rx")


def clips(db, site, run, review):
    """Delimit before filtering. A bad stop cannot mix actions from two legs."""
    ends = set(json.loads(review)) if review else set()
    seq = []
    for i, raw, label in db.execute(
        "SELECT idx,data,label FROM demo_frames WHERE site=? AND run=? ORDER BY idx",
        (site, run),
    ):
        if i in ends:
            label = "near"
        pad = json.loads(raw)["remote"]
        axes = [pad[k] for k in AXES]
        valid = not pad["keys"] and all(
            np.isfinite(x) and abs(x) <= 1.001 for x in axes
        )
        moving = max(map(abs, axes)) > 0.05
        if valid and (moving or label in STATES):
            seq.append((i, axes, label, moving))
        if label == "near":
            yield seq if valid and not moving and sum(r[3] for r in seq) >= 8 else []
            seq = []


def ridge(x, y):
    # Centred ridge has an unpenalized intercept. Fit on training episodes only.
    a = x - x.mean(0)
    w = np.linalg.solve(a.T @ a + 0.1 * np.eye(x.shape[1]), a.T @ (y - y.mean(0)))
    return np.vstack((w, y.mean(0) - x.mean(0) @ w))


def train(db, site, goal, embed=None):
    names = stations(goal)
    goal = " → ".join(names)
    groups = [{} for _ in names]
    usable = []
    reviewed = {}
    for run, ends in db.execute(
        "SELECT run,ends FROM demo_catalog WHERE site=? AND goal=? AND state='complete' ORDER BY started,run",
        (site, goal),
    ):
        if ends:
            reviewed[run] = json.loads(ends)
        for group, seq in zip(groups, clips(db, site, run, ends)):
            if seq:
                group[run] = seq
                if not usable or run != usable[-1]:
                    usable.append(run)
    if len(usable) < 2:
        raise ValueError(
            "需要同一场地、同一目标至少两段已保存示范，每段至少 8 帧有效摇杆动作，松杆停稳后标记已到附近"
        )
    if embed is None:
        from local_vision import SHA256, Retriever

        encoder = Retriever()

        def embed(jpeg):
            v = encoder.embed(jpeg)
            if encoder.session is None:
                raise ValueError("DINOv2 不可用")
            return v
    else:
        SHA256 = None
    holdout = usable[-1]
    legs = []
    for name, group in zip(names, groups):
        if holdout in group and len(group) >= 2:
            legs.append(fit(db, site, name, group, holdout, embed, SHA256))
        else:
            legs.append(dict(goal=name, available=len(group), test_n=0))
    if len(names) == 1:
        return legs[0]
    return dict(site=site, goal=goal, holdout=holdout, legs=legs, reviewed=reviewed)


def fit(db, site, goal, groups, holdout, embed, SHA256):
    samples = []
    labels = Counter()
    for run, seq in groups.items():
        for idx, axes, label, moving in seq:
            jpeg = db.execute(
                "SELECT jpeg FROM demo_frames WHERE site=? AND run=? AND idx=?",
                (site, run, idx),
            ).fetchone()[0]
            if label:
                labels[label] += 1
            samples.append(
                (embed(jpeg), axes, label, run == holdout, moving or label == "near")
            )
    x, y, l, test, use = map(np.asarray, zip(*samples))
    if not np.isfinite(x).all():
        raise ValueError("无效视觉特征")
    tr = use & ~test
    te = use & test
    w = ridge(x[tr], y[tr])
    pred = np.clip(x[te] @ w[:-1] + w[-1], -1, 1)
    out = dict(
        site=site,
        goal=goal,
        feature_sha256=SHA256,
        train=list(groups)[:-1],
        holdout=holdout,
        train_n=int(tr.sum()),
        test_n=int(te.sum()),
        axes=AXES,
        markers=dict(labels),
        weights=w.tolist(),
        mae=float(np.abs(pred - y[te]).mean()),
        per_axis_mae=np.abs(pred - y[te]).mean(0).tolist(),
        baseline_mae=float(np.abs(y[te] - y[tr].mean(0)).mean()),
        status_test_n=0,
    )
    tagged = np.isin(l, STATES)
    if len(set(l[tagged & ~test])) >= 2 and (tagged & test).any():
        targets = (l[:, None] == np.asarray(STATES)).astype(float)
        a = tagged & ~test
        b = tagged & test
        v = ridge(x[a], targets[a])
        guess = np.argmax(x[b] @ v[:-1] + v[-1], axis=1)
        out.update(
            classes=STATES,
            status_weights=v.tolist(),
            status_test_n=int(b.sum()),
            status_correct=int((np.asarray(STATES)[guess] == l[b]).sum()),
        )
    return out


def report(o):
    if "legs" in o:
        parts = [f"整趟留出 {o['holdout'][:8]}。"]
        for i, leg in enumerate(o["legs"], 1):
            if leg["test_n"]:
                parts.append(
                    f"第{i}站 {leg['goal']} · 训练 {leg['train_n']} 帧，测试 {leg['test_n']} 帧，误差 {leg['mae']:.3f}，基线 {leg['baseline_mae']:.3f}。"
                )
            else:
                parts.append(
                    f"第{i}站 {leg['goal']} · 有效 {leg['available']} 段，训练或留出数据不足。"
                )
        if o["reviewed"]:
            parts.append("含回放推定站点。")
        return " ".join(parts) + " 仅离线评估。"
    s = f"训练 {len(o['train'])} 段 {o['train_n']} 帧，留出最新整段 {o['test_n']} 帧。摇杆平均绝对误差 {o['mae']:.3f}，均值基线 {o['baseline_mae']:.3f}（越小越好）。"
    if o["status_test_n"]:
        s += f" 地标状态命中 {o['status_correct']}/{o['status_test_n']}。"
    return s + " 仅离线评估。"


if __name__ == "__main__":
    path, site, goal = sys.argv[1:]
    with sqlite3.connect(path) as db:
        try:
            result = train(db, site, goal)
        except ValueError as exc:
            print(
                str(exc)
                if "两段" in str(exc)
                else "视觉特征提取失败，请检查本机 DINOv2"
            )
            sys.exit(1)
        summary = ""
        if "legs" in result:
            try:
                model = arrival.train(db, site, goal)
                summary = arrival.save(db, site, goal, model)
            except (ValueError, KeyError, TypeError, np.linalg.LinAlgError):
                summary = "到达与进度训练未完成，请检查标记和视觉特征。"
        db.execute(
            "INSERT OR REPLACE INTO demo_models VALUES(?,?,?,?)",
            (site, goal, json.dumps(result, allow_nan=False), report(result)),
        )
    print(report(result), summary)
