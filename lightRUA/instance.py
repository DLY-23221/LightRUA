"""Image-space landmark measurements for heading feedback and stop reviews."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent / ".runtime/models"
WEIGHTS = {
    "nano-backbone.onnx": "530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4",
    "nano-head.onnx": "0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9",
}


def available():
    try:
        return hasattr(cv2, "TrackerNano_create") and all(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
            for name, digest in WEIGHTS.items()
        )
    except OSError:
        return False


def new_tracker():
    if not available():
        raise ValueError("NanoTrack weights unavailable")
    p = cv2.TrackerNano_Params()
    p.backbone, p.neckhead = (str(ROOT / name) for name in WEIGHTS)
    return cv2.TrackerNano_create(p)


def pixel_box(values, x):
    if not (
        isinstance(values, list)
        and len(values) == 4
        and type(x) is int
        and all(type(v) is int and 0 <= v <= 1000 for v in values)
        and values[0] <= x <= values[2]
    ):
        return None
    l, t, r, b = (round(v * s / 1000) for v, s in zip(values, (384, 216, 384, 216)))
    if 7 <= r - l <= 230 and 7 <= b - t <= 180 and r <= 280:
        return l, t, r - l, b - t


def flow_agrees(prev, cur, old, new):
    x, y, w, h = old
    mask = np.zeros_like(prev)
    mask[y : y + h, x : x + w] = 255
    pts = cv2.goodFeaturesToTrack(prev, 40, 0.01, 2, mask=mask)
    if pts is None or len(pts) < 3:
        return False
    opts = dict(winSize=(15, 15), maxLevel=2)
    f, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **opts)
    b, back, _ = cv2.calcOpticalFlowPyrLK(cur, prev, f, None, **opts)
    keep = ((ok & back).ravel() > 0) & (np.linalg.norm((b - pts)[:, 0], axis=1) < 1.5)
    if keep.sum() < max(3, len(pts) * 0.35):
        return False
    shift = np.median((f - pts)[keep, 0], axis=0)
    dx, dy, dw, dh = np.subtract(new, old)
    return bool(
        np.linalg.norm(shift - [dx + dw / 2, dy + dh / 2]) <= max(5, min(w, h) * 0.38)
    )


def trace(frames, box, tracker=None, *, check_flow=True):
    tracker = tracker if tracker is not None else new_tracker()
    track = []
    previous = None
    end = "complete"
    for stamp, jpeg in frames:
        if len(track) >= 48:
            end = "window"
            break
        if track and not 0 < stamp - track[-1]["stamp"] <= 1.1:
            end = "gap"
            break
        im = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            end = "image"
            break
        im = cv2.resize(im, (384, 216), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        score = None
        if not track:
            tracker.init(im, box)
        else:
            found, candidate = tracker.update(im)
            score = float(tracker.getTrackingScore())
            if not found or not score >= 0.65:
                end = "score"
                break
            x, y, w, h = candidate
            if check_flow and (
                min(x, y) < 1 or x + w > 280 or y + h >= 216 or min(w, h) < 5
            ):
                end = "edge"
                break
            if check_flow and not flow_agrees(previous, gray, box, candidate):
                end = "flow"
                break
            box = candidate
        previous = gray
        track.append(dict(stamp=stamp, box=list(map(int, box)), score=score))
    return dict(track=track, end=end)


def select_reference(frames, step, generation, stamp, pose, supported):
    candidates = [
        (t not in supported, abs(old.distance(pose) - 0.72), t, img)
        for i, g, t, old, img in frames
        if i == step
        and g == generation
        and 0.25 <= old.distance(pose) <= 1.05
        and 0 < stamp - t < 15
    ]
    if candidates:
        return min(candidates)[2:]


def redetect(template, gray):
    """Multi-scale normalized correlation. Reject a second comparable peak."""
    if min(template.shape) < 12 or template.std() < 14:
        return None
    area = gray[:, :280]
    hits = []
    for factor in (0.8, 1.0, 1.25, 1.55, 2.0, 2.5):
        h, w = [round(n * factor) for n in template.shape]
        if h > area.shape[0] or w > area.shape[1]:
            continue
        scaled = cv2.resize(template, (w, h))
        scores = cv2.matchTemplate(area, scaled, cv2.TM_CCOEFF_NORMED)
        for _ in range(2):
            _, value, _, (x, y) = cv2.minMaxLoc(scores)
            if value < 0.68:
                break
            hits.append((value, x, y, w, h))
            scores[
                max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1
            ] = -1
    if not hits:
        return None
    best, x, y, w, h = max(hits)
    if best < 0.79:
        return None
    for score, u, v, a, b in hits:
        if best - score < 0.09 and (
            abs(u + a / 2 - x - w / 2) > 0.5 * w or abs(v + b / 2 - y - h / 2) > 0.5 * h
        ):
            return None
    return x, y, w, h


def recover_refs(frames, track):
    """Only re-rank old references after loss. No track resumption or motion."""
    if len(track) < 4 or len(frames) - len(track) < 2:
        return []

    def gray(data):
        return cv2.resize(
            cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE),
            (384, 216),
        )

    x, y, w, h = track[0]["box"]
    template = gray(frames[0][1])[y : y + h, x : x + w]
    if min(template.shape) < 12:
        return []
    recovered = set()
    previous = None
    for t, data in frames[max(len(track), len(frames) - 10) :]:
        im = gray(data)
        rect = redetect(template, im)
        if previous and rect:
            old_t, old_im, old_rect = previous
            if 0 < t - old_t <= 1.1 and flow_agrees(old_im, im, old_rect, rect):
                recovered.update((old_t, t))
        previous = (t, im, rect) if rect else None
    return sorted(recovered)


class Growth:
    """Follow a small, isolated chromatic component at a supplied bearing.
    No fixed hue, label or map. Missing and competing matches end the track.
    """

    def __init__(self, seed):
        self.seed = self.last = seed
        self.stamp = None
        self.count = 0
        self.lost = False

    @staticmethod
    def components(jpeg):
        if not jpeg:
            return
        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return
        im = cv2.resize(im, (384, 216), interpolation=cv2.INTER_AREA)
        hue, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
        mask = np.uint8((s > 92) & (v > 72))
        mask[:, 282:] = 0
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        )
        for i in range(1, n):
            x, y, w, h, area = map(int, stats[i])
            if (
                area < 10
                or h < 6
                or w < 2
                or x + w >= 282
                or y + h >= 216
                or area < 0.28 * w * h
            ):
                continue
            region = np.s_[y : y + h, x : x + w]
            colors = hue[region][(labels[region] == i) & (mask[region] > 0)]
            if len(colors) < 8:
                continue
            color = int(np.argmax(np.bincount(colors)))
            yield x + w / 2, y + h, h, color

    @classmethod
    def start(cls, jpeg, x, y):
        if not x or not y or not (375 <= y <= 740):
            return
        seeds = [
            v
            for v in cls.components(jpeg)
            if abs(v[0] - 0.384 * x) <= 12
            and abs(v[1] - 0.216 * y) <= 12
            and v[2] <= 42
        ]
        if len(seeds) == 1:
            return cls(seeds[0])

    def update(self, stamp, jpeg):
        if self.lost:
            return False
        if self.stamp is not None and not 0 < stamp - self.stamp <= 1.1:
            self.lost = True
            return False
        x, y, h, _ = self.last
        matches = [
            v
            for v in self.components(jpeg)
            if abs((v[3] - self.seed[3] + 90) % 180 - 90) <= 15
            and abs(v[0] - x) <= max(10, h * 0.65)
            and abs(v[1] - y) <= max(9, h * 0.85)
            and h * 0.65 <= v[2] <= h * 1.85
        ]
        if len(matches) != 1:
            self.lost = True
            return False
        self.count += 1
        self.last = matches[0]
        self.stamp = stamp
        _, bottom, height, _ = self.last
        return (
            self.count >= 4
            and height >= max(30, self.seed[2] * 2)
            and bottom >= max(134, self.seed[1] + 16)
            and height >= h
        )

    def supports_stop(self, jpeg, x, y):
        """Require continuity with the optical track and a grounded current detection."""
        if self.lost or self.count < 4 or y < 560:
            return False
        old_x, old_bottom, old_height, _ = self.last
        if old_height < self.seed[2] * 1.6:
            return False
        matches = [
            v
            for v in self.components(jpeg)
            if abs((v[3] - self.seed[3] + 90) % 180 - 90) <= 15
            and abs(v[0] - old_x) <= max(14, old_height * 0.65)
            and old_bottom - 6 <= v[1] <= old_bottom + old_height
            and old_height * 0.85 <= v[2] <= old_height * 2
        ]
        if len(matches) != 1:
            return False
        cx, bottom, height, _ = matches[0]
        return (
            height >= max(30, self.seed[2] * 2)
            and bottom >= max(134, self.seed[1] + 16)
            and abs(cx - x * 0.384) <= 22
            and abs(bottom - y * 0.216) <= 26
        )


class BoxFlow:
    """Short-lived LK tracks within the original instance. Never re-seed on the background."""

    def __init__(self, jpeg, box):
        self.gray = self.decode(jpeg)
        self.box = np.asarray(box, dtype=float)
        self.initial_height = box[3]
        self.stamp = None
        self.count = 0
        self.near = False
        self.lost = self.gray is None

    @classmethod
    def start(cls, jpeg, obs):
        box = pixel_box(obs.get("target_box"), obs.get("target_x"))
        if (
            jpeg
            and box
            and obs.get("base_y")
            and abs(box[1] + box[3] - 0.216 * obs["base_y"]) <= 14
        ):
            return cls(jpeg, box)

    @staticmethod
    def decode(jpeg):
        if not jpeg:
            return
        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            return cv2.resize(im, (384, 216), interpolation=cv2.INTER_AREA)

    def update(self, stamp, jpeg):
        if self.lost:
            return
        self.lost = True
        if self.stamp is not None and not 0 < stamp - self.stamp <= 1.1:
            return
        cur = self.decode(jpeg)
        if cur is None:
            return
        x, y, w, h = self.box
        mask = np.zeros_like(cur)
        mask[max(0, round(y)) : round(y + h), round(x) : round(x + w)] = 255
        pts = cv2.goodFeaturesToTrack(self.gray, 60, 0.015, 2, mask=mask)
        if pts is None or len(pts) < 6:
            return
        opts = dict(winSize=(15, 15), maxLevel=2)
        out, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, cur, pts, None, **opts)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(cur, self.gray, out, None, **opts)
        keep = ((ok & valid).ravel() > 0) & (
            np.linalg.norm((back - pts)[:, 0], axis=1) < 1.4
        )
        if keep.sum() < 6:
            return
        mat, support = cv2.estimateAffinePartial2D(
            pts[keep], out[keep], ransacReprojThreshold=2
        )
        if mat is None or support.sum() < max(6, 0.5 * len(pts)):
            return
        scale = np.linalg.norm(mat[0, :2])
        u, v = mat @ [x + w / 2, y + h / 2, 1]
        if not (
            0.83 <= scale <= 1.48
            and abs(mat[1, 0]) < 0.22
            and abs(u - x - w / 2) < max(14, 0.9 * w)
            and abs(v - y - h / 2) < max(12, 0.55 * h)
        ):
            return
        w, h = w * scale, h * scale
        if not (w / 2 < u < 280 - w / 2 and 0 < v < 216 and v + h / 2 < 216):
            return
        self.gray, self.stamp, self.lost = cur, stamp, False
        self.box = np.array([u - w / 2, v - h / 2, w, h])
        self.count += 1
        self.near = bool(
            self.count >= 4 and h >= self.initial_height * 2 and v + h / 2 >= 134
        )
        return float(u)
