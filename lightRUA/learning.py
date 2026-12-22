"""Offline imitation and supervised fine-tuning of a four-way trajectory classifier."""

import argparse
import json
from pathlib import Path

import numpy as np

ACTIONS = ("stop", "forward", "left", "right")


def load_cases(root):
    seen = set()
    cases = []
    for path in sorted(root.rglob("manifest.json")):
        meta = json.loads(path.read_text())
        if meta["run"] in seen:
            raise ValueError("重复导出任务")
        seen.add(meta["run"])
        labels = {c["index"]: c["action"] for c in meta.get("corrections", [])}
        if not labels:
            continue
        with (path.parent / "observations.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                action = labels.pop(row["index"], None)
                if action is None:
                    continue
                if action not in ACTIONS:
                    raise ValueError("动作标签不存在")
                cases.append(
                    dict(
                        site=meta["site"],
                        date=meta["date"],
                        run=meta["run"],
                        index=row["index"],
                        prediction=row["prediction"],
                        action=action,
                    )
                )
        if labels:
            raise ValueError("有纠正标签未找到对应观察")
    return cases


def split(cases):
    # Prefer an unseen site. For one site, hold out the newest entire day.
    key = "site" if len({c["site"] for c in cases}) > 1 else "date"
    groups = sorted({c[key] for c in cases})
    if len(groups) < 2 or not all(groups):
        raise ValueError("至少需要两个已标注场地或两个采集日期")
    train = [c for c in cases if c[key] != groups[-1]]
    test = [c for c in cases if c[key] == groups[-1]]
    if {c["run"] for c in train} & {c["run"] for c in test}:
        raise ValueError("同一任务跨训练与评测集")
    return train, test


def matrix(cases):
    if not cases:
        raise ValueError("没有带纠正标签的样本")
    rows = []
    for c in cases:
        p = c["prediction"]
        path = (
            np.zeros((10, 3)) if p["stop"] else np.asarray(p["waypoints"], dtype=float)
        )
        if path.shape != (10, 3):
            raise ValueError("需要十个累计路点")
        rows.append([1, int(p["stop"]), *p["speed"], *path.flatten()])
    x = np.asarray(rows, dtype=float)
    if x.shape[1] != 35 or not np.isfinite(x).all():
        raise ValueError("轨迹数据无效")
    return x, np.array([ACTIONS.index(c["action"]) for c in cases])


def fit(cases, initial=None):
    x, y = matrix(cases)
    if len(set(y)) < 2:
        raise ValueError("至少需要两类人工纠正动作")
    w = np.zeros((x.shape[1], len(ACTIONS)))
    if initial is not None:
        if initial["actions"] != list(ACTIONS) or initial["format"] != "trajectory-v1":
            raise ValueError("策略格式不匹配")
        w = np.array(initial["weights"], dtype=float)
        if w.shape != (35, 4) or not np.isfinite(w).all():
            raise ValueError("无效参数")
    truth = np.eye(len(ACTIONS))[y]
    for _ in range(250):
        logits = x @ w
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        w -= 0.12 * (x.T @ (probs - truth) / len(x) + 0.002 * w)
    return dict(format="trajectory-v1", actions=list(ACTIONS), weights=w.tolist())


def accuracy(model, cases):
    x, y = matrix(cases)
    return float(np.mean((x @ np.asarray(model["weights"])).argmax(axis=1) == y))


def train(cases, initial=None):
    train_set, test = split(cases)
    prior = set()
    prior_runs = set()
    if initial is not None:
        if not initial.get("train_groups") or not initial.get("train_runs"):
            raise ValueError("初始模型缺少训练来源")
        prior = {tuple(pair) for pair in initial["train_groups"]}
        prior_runs = set(initial["train_runs"])
        if any((c["site"], c["date"]) in prior or c["run"] in prior_runs for c in test):
            raise ValueError("初始模型已使用当前评测组")
        if len({c["site"] for c in cases}) > 1 and {a for a, b in prior} & {
            c["site"] for c in test
        }:
            raise ValueError("初始模型已使用当前评测场地")
    model = fit(train_set, initial)
    model["train_groups"] = sorted(prior | {(c["site"], c["date"]) for c in train_set})
    model["train_runs"] = sorted(prior_runs | {c["run"] for c in train_set})
    return dict(
        model=model,
        train=len(train_set),
        test=len(test),
        held_out_accuracy=accuracy(model, test),
        before=accuracy(initial, test) if initial else None,
        test_groups=sorted({(s["site"], s["date"]) for s in test}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = train(
        load_cases(args.exports),
        json.loads(args.initial.read_text())["model"] if args.initial else None,
    )
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print({k: v for k, v in result.items() if k != "model"})
