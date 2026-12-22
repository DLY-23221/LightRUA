"""Site-specific RGB landmark and route estimates. Logging only, no control API."""

import json
import re

import numpy as np

from local_vision import SHA256, Retriever
from teaching import stations


def matches(goal, steps):
    names = stations(goal)
    if len(names) != len(steps) or len(names) < 2:
        return False

    def normalize(s):
        text = re.sub(r"^(?:前往|走到|抵达|到达|去往)", "", s)
        text = re.sub(r"(?:跟前|附近|前面|停下|停车|[。 ，,])+$", "", text)
        return re.sub(r"([红白黑蓝黄绿灰])色(?:大)?门", r"\1门", text)

    for name, step in zip(names, steps):
        if re.fullmatch("返回起点|回到起点|回起点", normalize(name)):
            if step["kind"] != "return":
                return False
            continue
        if step["kind"] != "go":
            return False
        key = normalize(name)
        actual = normalize(step["goal"])
        if len(key) < 2 or not re.search(
            re.escape(key).replace("旁", "旁(?:边)?的?(?:[红白黑蓝黄绿灰]色)?") + "$",
            actual,
        ):
            return False
    return True


def sample(rows, n):
    ends = [i for i, (_, _, label) in enumerate(rows) if label == "near"]
    if len(ends) != n:
        return
    points = np.array([[d["odom"][key] for key in ("x", "y")] for _, d, _ in rows])
    if not np.isfinite(points).all():
        return
    legs = []
    for start, end in zip([0] + ends, ends):
        stop = rows[end][1]
        pad, odo = stop["remote"], stop["odom"]
        if (
            pad["keys"]
            or not all(abs(pad[k]) <= 0.05 for k in ("lx", "ly", "rx"))
            or not (odo["speed"] <= 0.025 and abs(odo["omega"]) <= 0.055)
        ):
            return
        xy = points[start : end + 1]
        dist = np.linalg.norm(xy - xy[-1], axis=1)
        far = np.flatnonzero(dist >= 1.5)
        if len(far) < 8:
            return
        # Only these proxy negatives and the annotated end train the classifier.
        neg = set(far[np.linspace(0, len(far) - 1, 8, dtype=int)])
        neg.update(np.flatnonzero(dist >= d)[-1] for d in (0.8, 1.0, 1.2))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        frac = arc / arc[-1]
        refs = set(np.searchsorted(frac, np.linspace(0, 1, 16)))
        refs.add(end - start)
        legs.append(
            [
                (
                    rows[start + int(i)][0],
                    int(i == end - start) if i in neg or i == end - start else -1,
                    float(frac[i]),
                    i in refs,
                )
                for i in sorted(neg | refs)
            ]
        )
    return legs


def fit(trips):
    features, labels = zip(*[(f, y) for seq in trips for f, y, _, _ in seq if y >= 0])
    x = np.array(features, dtype=float)
    y = np.asarray(labels, dtype=bool)
    weights = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    center = weights @ x
    z = x - center
    w = np.linalg.solve(
        (z.T * weights) @ z + 0.01 * np.eye(x.shape[1]),
        (z.T * weights) @ (y.astype(float) - 0.5),
    )
    return dict(
        w=w.tolist(),
        bias=float(0.5 - center @ w),
        refs=[[(p, f.tolist()) for f, _, p, ref in seq if ref] for seq in trips],
    )


class Estimate:
    def __init__(self, leg):
        self.w = np.array(leg["w"])
        self.bias = leg["bias"]
        self.refs = [
            (np.array(p), np.array(x, dtype=np.float32))
            for p, x in (zip(*seq) for seq in leg["refs"])
        ]
        self.last = None

    def update(self, f):
        values = []
        for p, x in self.refs:
            scores = x @ f
            if self.last is not None:
                scores = scores - 0.04 * np.abs(p - self.last)
            values.append(p[scores.argmax()])
        self.last = float(np.median(values))
        score = float(f @ self.w + self.bias)
        if not np.isfinite(score):
            raise ValueError("无效视觉特征")
        return dict(
            score=round(score, 5),
            near=score >= 0.5,
            progress=round(self.last, 4),
            spread=round(float(np.ptp(values)), 4),
        )


def evaluate(trips):
    hits = early = neg = 0
    errors = []
    for i, seq in enumerate(trips):
        estimator = Estimate(fit(trips[:i] + trips[i + 1 :]))
        for f, y, p, ref in seq:
            out = estimator.update(f)
            if y == 1:
                hits += int(out["near"])
            elif y == 0:
                neg += 1
                early += int(out["near"])
            if ref:
                errors.append(abs(out["progress"] - p))
    return dict(
        hits=hits,
        early=early,
        negative=neg,
        progress_mae=float(np.mean(errors)),
        refs=len(errors),
    )


def train(db, site, goal, embed=None):
    names = stations(goal)
    if len(names) < 2:
        return
    selected = {}
    for (run,) in db.execute(
        "SELECT run FROM demo_catalog WHERE site=? AND goal=? AND state='complete' AND ends IS NULL ORDER BY started,run",
        (site, goal),
    ):
        rows = [
            (i, json.loads(d), label)
            for i, d, label in db.execute(
                "SELECT idx,data,label FROM demo_frames WHERE site=? AND run=? ORDER BY idx",
                (site, run),
            )
        ]
        legs = sample(rows, len(names))
        if legs:
            selected[run] = legs
    if len(selected) < 3:
        return
    if embed is None:
        vision = Retriever()

        def embed(pic):
            f = vision.embed(pic)
            if vision.session is None:
                raise ValueError("需要 DINOv2")
            return f

    groups = [[] for _ in names]
    for run, legs in selected.items():
        cache = {}
        for group, rows in zip(groups, legs):
            seq = []
            for idx, y, p, ref in rows:
                if idx not in cache:
                    pic = db.execute(
                        "SELECT jpeg FROM demo_frames WHERE site=? AND run=? AND idx=?",
                        (site, run, idx),
                    ).fetchone()[0]
                    cache[idx] = embed(pic)
                seq.append((cache[idx], y, p, ref))
            group.append(seq)
    return dict(
        feature_sha256=SHA256,
        runs=list(selected),
        legs=[
            dict(goal=name, metrics=evaluate(trips), **fit(trips))
            for name, trips in zip(names, groups)
        ],
    )


def save(db, site, goal, model):
    if model is None:
        db.execute("DELETE FROM demo_arrival WHERE site=? AND goal=?", (site, goal))
        return ""
    n = len(model["runs"])
    report = f"到达与进度仅记录，{n} 趟逐趟留出。"
    for i, leg in enumerate(model["legs"], 1):
        m = leg["metrics"]
        report += f"第{i}站终点命中 {m['hits']}/{n}，过程帧提前触发 {m['early']}/{m['negative']}，进度平均误差 {100 * m['progress_mae']:.1f} 个百分点。"
    db.execute(
        "INSERT OR REPLACE INTO demo_arrival VALUES(?,?,?,?)",
        (site, goal, json.dumps(model, allow_nan=False, separators=(",", ":")), report),
    )
    return report


class Shadow:
    @classmethod
    def load(cls, db, site, steps):
        goals = [
            g
            for (g,) in db.execute(
                "SELECT goal FROM demo_arrival WHERE site=?", (site,)
            )
            if matches(g, steps)
        ]
        if len(goals) != 1:
            return
        row = db.execute(
            "SELECT data FROM demo_arrival WHERE site=? AND goal=?", (site, goals[0])
        ).fetchone()
        data = json.loads(row[0])
        if data["feature_sha256"] == SHA256 and len(data["legs"]) == len(steps):
            return cls(data)

    def __init__(self, data):
        self.legs = data["legs"]
        self.step = None

    def predict(self, step, f):
        if step != self.step:
            self.estimator = Estimate(self.legs[step])
            self.step = step
        return dict(station=self.legs[step]["goal"], **self.estimator.update(f))
