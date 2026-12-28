"""Image-space landmark measurements for heading feedback and stop reviews."""

import hashlib
import math
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# AS2-W, 384 x 216 normalized front view.
MOUNT_OUTLINES = (
    [(251, 21), (267, 0), (320, 0), (384, 21), (384, 41), (326, 30), (253, 24)],
    [
        (384, 25),
        (384, 216),
        (334, 216),
        (321, 163),
        (327, 147),
        (322, 114),
        (286, 89),
        (285, 76),
        (298, 64),
    ],
)
MOUNT_MASK = np.zeros((216, 384), dtype=np.uint8)
for outline in MOUNT_OUTLINES:
    cv2.fillPoly(MOUNT_MASK, [np.asarray(outline, np.int32)], 1)
MOUNT_MASK = cv2.dilate(MOUNT_MASK, np.ones((5, 5), np.uint8)).astype(bool)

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
    left, t, r, b = (round(v * s / 1000) for v, s in zip(values, (384, 216, 384, 216)))
    if 7 <= r - left <= 230 and 7 <= b - t <= 180 and r <= 280:
        return left, t, r - left, b - t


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


def turn_shift(frames, step, epoch, previous, stamp):
    """Horizontal LK search prior at 384px. Never replace optical evidence by odometry."""
    if len(frames) < 2 or previous is None or not 0 < stamp - previous <= 1.1:
        return 0
    a, b = frames[-2], frames[-1]
    if a[:3] != (step, epoch, previous) or b[:3] != (step, epoch, stamp):
        return 0
    yaw = math.remainder(b[3].yaw - a[3].yaw, math.tau)
    if 0.065 <= abs(yaw) <= 0.48 and a[3].distance(b[3]) <= 0.55:
        # Approximate wide-angle lens. The optical fit refines this estimate.
        return 135 * yaw
    return 0


def bidirectional_flow(prev, cur, points, window, shift):
    opts = dict(winSize=(window, window), maxLevel=2)
    delta = np.float32([shift, 0])
    if shift:
        opts["flags"] = cv2.OPTFLOW_USE_INITIAL_FLOW
    out, ok, _ = cv2.calcOpticalFlowPyrLK(
        prev, cur, points, points + delta if shift else None, **opts
    )
    back, valid, _ = cv2.calcOpticalFlowPyrLK(
        cur, prev, out, out - delta if shift else None, **opts
    )
    keep = ((ok & valid).ravel() > 0) & (
        np.linalg.norm((back - points)[:, 0], axis=1) < 1.4
    )
    return out, keep


@dataclass
class TrackSeed:
    """A scoped bearing prior for late initialization. No identity or arrival vote."""

    owner: tuple
    origin: object
    x: float
    y: float
    goal: str
    tint: int | None = None

    def acquire(self, owner, pose, jpeg):
        if owner != self.owner or not pose or not self.x or not self.y:
            return
        yaw = math.remainder(pose.yaw - self.origin.yaw, math.tau)
        projected = self.x + math.degrees(yaw) * 10
        if not 0 < projected < 735 or abs(yaw) > 0.55:
            return
        expected = self.tint
        if expected is None:
            import vocabulary

            label = vocabulary.query_label(self.goal) or ""
            if label.startswith("red ") or self.goal.startswith("红色"):
                expected = 0
        tracker = Growth.start(jpeg, projected, self.y)
        if not tracker and expected is not None and 375 <= self.y <= 740:
            # A distant noun anchor is coarse. Permit only one isolated
            # colour-consistent component, never a vote for arrival.
            matches = [
                v
                for v in Growth.components(jpeg)
                if abs(v[0] - 0.384 * projected) <= 28
                and abs(v[1] - 0.216 * self.y) <= 18
                and 6 <= v[2] <= 24
                and abs((v[3] - expected + 90) % 180 - 90) <= 15
            ]
            if len(matches) == 1:
                tracker = Growth(matches[0], BoxFlow.decode(jpeg))
        if not tracker:
            return
        hue = tracker.seed[3]
        if expected is not None and abs((hue - expected + 90) % 180 - 90) > 18:
            return
        return tracker


class Growth:
    """Follow a small, isolated chromatic component at a supplied bearing.
    No fixed hue, label or map. Missing and competing matches end the track.
    """

    def __init__(self, seed, gray=None):
        self.seed = self.last = seed
        self.stamp = None
        self.count = 0
        self.lost = False
        self.gray = gray
        self.recent = []
        self.rapid_expansion = False
        self.strong_streak = 0
        self.edge = False
        self.strong = False
        self.metric_views = []

    def pair_pose(self, stamp, pose):
        """Pair only consecutive, strong detections with exposure-time odometry."""
        if self.lost or not self.strong or stamp != self.stamp or pose is None:
            self.metric_views.clear()
            return
        if self.metric_views and not 0 < stamp - self.metric_views[-1][0] <= 1.1:
            self.metric_views.clear()
        self.metric_views = self.metric_views[-15:] + [(stamp, pose, self.last)]

    def motion_projection(self, jpeg, pose):
        """Test a neighbourhood stop using multiple approach baselines.

        For a rigid, approximately frontal patch, h_stop / h_i = 1 + d_i / Z.
        Estimate Z independently over a straight suffix. Never use this noisy
        estimate as clearance, a translation budget or an object identity.
        """
        if (
            self.lost
            or self.edge
            or self.seed[2] > 14
            or self.strong_streak < 7
            or not self.metric_views
            or self.metric_views[-1][0] != self.stamp
        ):
            return
        stop = self.stop_component(jpeg)
        if not stop:
            return
        cx, bottom, height = stop
        if (
            not 96 <= cx <= 266
            or abs(cx - self.last[0]) > 12
            or abs(bottom - self.last[1]) > 12
            or not 0.90 <= height / self.last[2] <= 1.35
        ):
            return
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        samples = []
        last_d = 0
        for _, p, (x, y, h, _) in reversed(self.metric_views):
            dx, dy = pose.x - p.x, pose.y - p.y
            d = dx * c + dy * s
            if (
                abs(math.remainder(p.yaw - pose.yaw, math.tau)) > 0.16
                or abs(dx * s - dy * c) > 0.30
                or d < last_d - 0.06
                or d > 3.5
                or abs(cx - x) > 42
                or y > bottom + 4
            ):
                break
            last_d = d
            if d >= 0.5 and height >= 1.32 * h:
                samples.append((d, d * h / (height - h)))
        if len(samples) < 5 or samples[-1][0] - samples[0][0] < 0.95:
            return
        ranges = np.array([z for _, z in samples])
        z = float(np.median(ranges))
        if not 0.35 <= z <= 1.55 or np.quantile(abs(ranges - z), 0.75) > 0.2 * z:
            return
        return StopProjection(cx, bottom, height / self.seed[2], z)

    @staticmethod
    def components(jpeg, tint=None):
        if not jpeg:
            return
        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return
        im = cv2.resize(im, (384, 216), interpolation=cv2.INTER_AREA)
        hue, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
        mask = np.uint8((s > 92) & (v > 72))
        if tint is not None:
            # The initial lock still requires a saturated object. Small JPEG
            # patches lose saturation, so follow only the original hue.
            distance = abs((hue.astype(np.int16) - tint + 90) % 180 - 90)
            mask = np.uint8((s > 50) & (v > 62) & (distance <= 23))
        mask[MOUNT_MASK] = 0
        if tint is None:
            # Initial seeds need a fully visible body. An existing track may
            # still follow the target through the visible strip below the mount.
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
                or (tint is None and x + w >= 282)
                or (tint is not None and MOUNT_MASK[y : y + h, x : x + w].any())
                or y + h >= 216
                or area < 0.28 * w * h
            ):
                continue
            region = np.s_[y : y + h, x : x + w]
            colors = hue[region][(labels[region] == i) & (mask[region] > 0)]
            if len(colors) < 8:
                continue
            color = int(np.argmax(np.bincount(colors)))
            if tint is None:
                yield x + w / 2, y + h, h, color
            else:
                core = (
                    (labels[region] == i) & (s[region] > 92) & (distance[region] <= 15)
                )
                yield (x + w / 2, y + h, h, color), bool(core.sum() >= 8), w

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
            return cls(seeds[0], BoxFlow.decode(jpeg))

    def projected_center(self, cur, shift=0):
        if self.gray is None or cur is None:
            return
        x, y, h, _ = self.last
        pt = np.array([[[x, y - h / 2]]], np.float32)
        out, keep = bidirectional_flow(self.gray, cur, pt, 17, shift)
        residual = np.linalg.norm((out - pt).ravel() - [shift, 0])
        if keep.item() and residual < (max(10, abs(shift) * 0.45) if shift else 30):
            return out.ravel()

    def leaving_view(self, width):
        # Require persistent outward drift and growth, not a pan past a
        # distant object. Estimate when its outer edge reaches the RGB mask.
        x, bottom, h, _ = self.last
        # A distant track can slide behind the chassis before appreciable
        # expansion. Ask for a new bearing, never infer proximity from drift.
        if self.strong_streak >= 5 and self.count >= 6 and len(self.recent) == 3:
            (ta, a, _), (_, b, _), (tc, c, _) = self.recent
            sign = 1 if x > 141 else -1
            if (
                0 < tc - ta <= 1.4
                and min(x, 282 - x) <= 16
                and sign * (b - a) >= 3
                and sign * (c - b) >= 3
                and abs(c - a) >= 12
                and bottom >= self.seed[1] - 3
                and h >= self.seed[2]
            ):
                return True
        if (
            not self.strong
            or self.count < 6
            or h < max(22, 2.4 * self.seed[2])
            or bottom < max(122, self.seed[1] + 14)
        ):
            return False
        (t0, x0, h0), (_, x1, h1), (t2, _, _) = self.recent
        sign = 1 if x > 141 else -1
        margin = min(x, 282 - x) - width / 2
        return (
            0 < margin <= 22
            and h0 < h
            and h1 <= h
            and sign * (x - x1) > 1
            and sign * (x1 - x0) > 1
            and margin <= 1.5 * sign * (x - x0) / (t2 - t0)
        )

    def split_body(self, jpeg, projected, parts):
        """A contrasting label can split the hue mask inside one saturated body."""
        u, v = projected
        _, base, h, _ = self.last
        pieces = [
            (box, w)
            for box, strong, w in parts
            if strong
            and abs(box[0] - u) <= max(4, h * 0.18)
            and abs(box[1] - box[2] / 2 - v) < h * 0.75
            and abs((box[3] - self.seed[3] + 90) % 180 - 90) <= 15
        ]
        if len(pieces) != 2:
            return
        (a, wa), (b, wb) = sorted(pieces, key=lambda p: p[0][1])
        top = a[1] - a[2]
        span = b[1] - top
        if not (
            a[1] <= b[1] - b[2]
            and abs(a[0] - b[0]) <= min(wa, wb) * 0.5
            and 0.72 * h <= span <= 1.65 * h
            and a[2] + b[2] >= 0.55 * span
            and abs(b[1] - base) <= 0.85 * h
            and abs((top + b[1]) / 2 - v) <= max(5, h * 0.35)
        ):
            return
        # Both ends must belong to one unbroken full-colour component.
        bodies = [
            m
            for m in self.components(jpeg)
            if abs(m[0] - u) <= 4
            and abs(m[1] - b[1]) <= max(3, h * 0.2)
            and abs(m[1] - m[2] - top) <= max(3, h * 0.2)
        ]
        if len(bodies) == 1:
            return ((a[0] + b[0]) / 2, b[1], span, b[3]), True, max(wa, wb)

    def update(self, stamp, jpeg, *, shift=0):
        if self.lost:
            return False
        if self.stamp is not None and not 0 < stamp - self.stamp <= 1.1:
            self.lost = True
            return False
        x, y, h, _ = self.last
        small = self.seed[2] <= 14
        cur = BoxFlow.decode(jpeg) if small else None
        projected = self.projected_center(cur, shift) if small else None
        matches = []
        parts = list(self.components(jpeg, self.seed[3] if small else None))
        for candidate in parts:
            v, strong, width = candidate if small else (candidate, True, 0)
            if not (h * 0.65 <= v[2] <= h * 1.85 and abs(v[1] - y) <= max(9, h * 0.85)):
                continue
            if projected is not None:
                if abs(v[0] - projected[0]) > max(6, h * 0.4) or abs(
                    v[1] - v[2] / 2 - projected[1]
                ) > max(5, h * 0.4):
                    continue
            elif (
                not strong
                or abs((v[3] - self.seed[3] + 90) % 180 - 90) > 15
                or abs(v[0] - x) > max(10, h * 0.65)
                or (shift and abs(v[0] - x - shift) > max(10, abs(shift) * 0.45))
            ):
                continue
            matches.append((v, strong, width))
        if small and not matches and projected is not None:
            joined = self.split_body(jpeg, projected, parts)
            # A pale halo may merge into the patch and distort its extent.
            # Accept only a unique saturated core at the same flow location.
            matches = (
                [joined]
                if joined
                else [
                    (v, True, 0)
                    for v in self.components(jpeg)
                    if abs((v[3] - self.seed[3] + 90) % 180 - 90) <= 15
                    and abs(v[0] - projected[0]) <= 4
                    and abs(v[1] - v[2] / 2 - projected[1]) <= 4
                    and abs(v[1] - y) <= max(9, h * 0.85)
                    and h * 0.65 <= v[2] <= h * 1.85
                ]
            )
        if len(matches) != 1:
            self.lost = True
            return False
        self.count += 1
        self.last, self.strong, width = matches[0]
        self.strong_streak = self.strong_streak + 1 if self.strong else 0
        self.stamp, self.gray = stamp, cur
        self.recent = self.recent[-2:] + [(stamp, self.last[0], self.last[2])]
        self.edge = small and self.leaving_view(width)
        if self.edge:
            return True
        _, bottom, height, _ = self.last
        # A tall object may be cropped and its component shrink on the
        # very next frame. Stop for observation before the extent collapses.
        self.rapid_expansion = bool(
            not small
            and self.count >= 6
            and self.strong_streak >= 3
            and height >= max(55, self.seed[2] * 3)
            and bottom >= max(128, self.seed[1] + 20)
            and self.recent[0][2] < self.recent[1][2] < height
        )
        return self.rapid_expansion or (
            self.strong
            and self.count >= 4
            and height >= max(30, self.seed[2] * 2)
            and bottom >= max(134, self.seed[1] + 16)
            and height >= h
        )

    def lost_bearing(self, frames, step, epoch, stamp, origin):
        """Retain a direction for one stationary observation, never a new identity."""
        if (
            not self.lost
            or not origin
            or self.count < 8
            or self.strong_streak < 3
            or len(frames) < 2
            or self.seed[2] > 14
            or len(self.recent) != 3
        ):
            return
        a, b = frames[-2], frames[-1]
        if (
            a[:3] != (step, epoch, self.stamp)
            or b[:3] != (step, epoch, stamp)
            or not 0 < stamp - self.stamp <= 0.85
            or a[3].distance(b[3]) > 0.4
            or a[3].distance(origin) < 1.3
        ):
            return
        h0, h1, h2 = (p[2] for p in self.recent)
        cx, bottom, _, _ = self.last
        if (
            h0 <= h1 <= h2
            and h1 >= max(18, 2.5 * self.seed[2])
            and bottom >= self.seed[1] + 12
        ):
            return b[3], a[3].yaw + math.radians((192 - cx) / 3.84)

    def nearby(self, travel):
        """Coarse range cue for a small tracked object, never a motion command.

        For a fixed object approached head-on, the apparent size ratio is
        (travel + remaining) / remaining. Use the smaller of the last two
        extents to reject a one-frame jump. This is not calibrated depth.
        """
        if (
            self.lost
            or self.edge
            or self.count < 8
            or self.strong_streak < 3
            or self.seed[2] > 14
            or travel < 1
            or self.last[1] < 134
        ):
            return False
        h0, h1, h2 = (v[2] for v in self.recent)
        ratio = min(h1, h2) / self.seed[2]
        return bool(h0 <= h1 <= h2 and ratio >= 2.5 and travel <= 1.85 * (ratio - 1))

    def stop_component(self, jpeg):
        """Find a unique enlarged patch before requesting a semantic judgment."""
        if self.lost or self.count < 4:
            return
        old_x, old_bottom, old_height, _ = self.last
        if old_height < self.seed[2] * 1.6:
            return
        matches = [
            v
            for v in self.components(jpeg)
            if abs((v[3] - self.seed[3] + 90) % 180 - 90) <= 15
            and abs(v[0] - old_x) <= max(14, old_height * 0.65)
            and old_bottom - 6 <= v[1] <= old_bottom + old_height
            and old_height * 0.85 <= v[2] <= old_height * 2
        ]
        if len(matches) != 1:
            return
        cx, bottom, height, _ = matches[0]
        if height >= max(30, self.seed[2] * 2) and bottom >= max(
            134, self.seed[1] + 16
        ):
            return cx, bottom, height

    def supports_stop(self, jpeg, x, y, *, strict=False):
        """Require continuity with the optical track and a grounded current detection."""
        component = self.stop_component(jpeg)
        if not component or y < 560:
            return False
        cx, bottom, height = component
        old_x, old_bottom, old_height, _ = self.last
        if strict and not (
            abs(cx - old_x) <= 12
            and abs(cx - x * 0.384) <= 10
            and abs(bottom - y * 0.216) <= 12
            and abs(bottom - old_bottom) <= 12
            and 0.9 * old_height <= height <= 1.35 * old_height
        ):
            return False
        return abs(cx - x * 0.384) <= 22 and abs(bottom - y * 0.216) <= 26


@dataclass(frozen=True)
class StopProjection:
    center: float
    bottom: int
    scale: float
    range_m: float

    def agrees(self, x, y):
        return abs(0.384 * x - self.center) <= 12 and abs(0.216 * y - self.bottom) <= 8


class EdgeWatch:
    """Weak bearing only. May request a stationary view, never a visit or velocity."""

    def __init__(self, seed, origin):
        self.seed = seed
        self.origin = origin
        self.ray = origin.yaw + math.radians((192 - seed[0]) / 3.84)
        self.frames = []

    @classmethod
    def start(cls, jpeg, x, origin):
        if not origin or not x:
            return
        seeds = [
            p
            for p in Growth.components(jpeg)
            if abs(p[0] - 0.384 * x) <= 10 and 94 <= p[1] <= 128 and p[2] <= 14
        ]
        if len(seeds) == 1:
            return cls(seeds[0], origin)

    def update(self, stamp, jpeg, pose):
        if not pose or (self.frames and not 0 < stamp - self.frames[-1][0] <= 0.85):
            self.frames.clear()
            return
        _, y, h, tint = self.seed
        candidates = []
        for (cx, bottom, height, color), strong, width in Growth.components(jpeg, tint):
            ray = pose.yaw + math.radians((192 - cx) / 3.84)
            if (
                strong
                and abs((color - tint + 90) % 180 - 90) <= 15
                and h <= height <= h * 4.5
                and y - 4 <= bottom <= y + 48
                and abs(math.remainder(ray - self.ray, math.tau)) <= math.radians(18)
            ):
                candidates.append((cx, bottom, height, ray, width))
        if len(candidates) != 1:
            self.frames.clear()
            return
        cx, bottom, height, ray, width = candidates[0]
        if self.frames and abs(
            math.remainder(ray - self.frames[-1][1], math.tau)
        ) > math.radians(9):
            self.frames.clear()
        self.frames = self.frames[-2:] + [(stamp, ray, height)]
        if (
            len(self.frames) == 3
            and self.origin.distance(pose) >= 1.3
            and min(cx, 282 - cx) - width / 2 <= 24
            and height >= max(18, 2.25 * h)
            and bottom >= y + 8
            and min(f[2] for f in self.frames) >= 1.5 * h
            and height >= self.frames[0][2]
        ):
            return ray


class BoxFlow:
    """Short-lived LK tracks within the original instance. Never re-seed on the background."""

    def __init__(self, jpeg, box):
        self.gray = self.decode(jpeg)
        self.box = np.asarray(box, dtype=float)
        self.initial_height = box[3]
        self.initial_bottom = box[1] + box[3]
        self.extents = []
        self.stamp = None
        self.count = 0
        self.near = False
        self.review_on_loss = False
        self.lost = self.gray is None

    def nearby(self, travel):
        """Conservative proximity cue for a fully visible expanding LK track."""
        x, y, w, h = self.box
        ratio = h / self.initial_height
        return bool(
            self.near
            and not self.lost
            and self.count >= 8
            and self.stamp is not None
            and x > 0
            and x + w < 280
            and y > 0
            and y + h >= 134
            and y + h - self.initial_bottom >= 18
            and ratio >= 2.5
            and 1 <= travel <= 1.85 * (ratio - 1)
        )

    def stop_projection(self, jpeg, travel):
        """Re-measure a loose seed after braking without reviving a lost track.

        The initial cloud box may include bare floor below the object. Its
        scaled bottom is not a contact point. Require an independently visible
        lower edge and an LK transform from the final moving observation.
        """
        if (
            not self.near
            or self.lost
            or self.count < 8
            or not self.stamp
            or travel < 1
            or self.box[3] < 2 * self.initial_height
            or self.box[1] < 0
        ):
            return
        # Pairwise verification only, no modification of the running LK track.
        measured = copy(self)
        measured.stamp = None
        u = measured.update(0, jpeg)
        if u is None:
            return
        x, y, w, h = measured.box
        ratio = h / self.initial_height
        if (
            not 0.95 <= h / self.box[3] <= 1.24
            or abs(u - self.box[0] - self.box[2] / 2) > 12
            or y <= 0
            or w < 18
            or ratio < 2.1
            or travel > 1.85 * (ratio - 1)
        ):
            return
        # A broad horizontal contrast edge followed by a quiet strip. Reject
        # clutter below it and do not choose an edge from the cloud answer.
        left, right = round(x + 0.27 * w), round(x + 0.73 * w)
        strip = measured.gray[:, left:right]
        gradient = np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
        start, end = round(y + 0.55 * h), round(y + h)
        if end - start < 12:
            return
        bottom = int(start + np.argmax(gradient[start:end]))
        if (
            bottom < 128
            or bottom > end - 10
            or gradient[bottom] < 200
            or np.median(gradient[bottom + 5 : end]) > 45
        ):
            return
        return StopProjection(
            float(u), bottom, float(ratio), float(travel / (ratio - 1))
        )

    def bridge(self, frames, end):
        """Chain adjacent exposures through braking. Commit only a complete bridge."""
        if (
            not self.near
            or self.lost
            or self.stamp is None
            or not 0 < end - self.stamp <= 3
        ):
            return False
        trial = copy(self)
        for stamp, image in frames:
            if not self.stamp < stamp < end:
                continue
            if (
                stamp - trial.stamp > 0.5
                or trial.update(stamp, image) is None
                or not trial.near
            ):
                return False
        if trial.stamp == self.stamp or end - trial.stamp > 0.5:
            return False
        self.box, self.gray, self.stamp = trial.box, trial.gray, trial.stamp
        return True

    def supports_stop(self, jpeg, x, y):
        left, top, width, height = self.box
        if (
            self.lost
            or not self.near
            or abs(left + width / 2 - 0.384 * x) > min(14, width * 0.3)
            or abs(top + height - 0.216 * y) > 10
        ):
            return False
        current = self.decode(jpeg)
        box = tuple(round(v) for v in self.box)
        if current is None:
            return False
        if flow_agrees(self.gray, current, box, box):
            return True
        # Braking can move an otherwise consistent small box. Locate it by
        # appearance first, then ask optical flow to verify that displacement.
        left, t, w, h = box
        if (
            self.count < 8
            or min(w, h) < 8
            or min(left, t) < 0
            or left + w > 384
            or t + h > 216
        ):
            return False
        template = self.gray[t : t + h, left : left + w]
        if template.std() < 8:
            return False
        scores = cv2.matchTemplate(current, template, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        if (
            best < 0.72
            or abs(u - left) > min(18, w * 0.35)
            or abs(v - t) > 10
            or abs(u + w / 2 - 0.384 * x) > min(14, w * 0.3)
            or abs(v + h - 0.216 * y) > 10
        ):
            return False
        scores[
            max(0, v - h // 2) : v + h // 2 + 1, max(0, u - w // 2) : u + w // 2 + 1
        ] = -1
        return best - scores.max() > 0.08 and flow_agrees(
            self.gray, current, box, (u, v, w, h)
        )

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

    def stop_alignment(self, jpeg, travel):
        """Register the last trusted patch to the parked view. Never re-arm steering."""
        if not (
            ((self.near and not self.lost) or (self.review_on_loss and self.lost))
            and self.count >= 4
            and self.gray is not None
            and travel > 0
        ):
            return
        cur = self.decode(jpeg)
        if cur is None:
            return
        fit = self._fit(cur, 0)
        if fit is None:
            return
        mat, u, v, w, h, pts, keep, inliers = fit
        ratio = h / self.initial_height
        bottom = v + h / 2
        # A minority of points may survive braking blur. Demand agreement of
        # the warped patch itself, rather than relaxing the online LK tracker.
        if (
            inliers < max(6, 0.35 * keep.sum())
            or v < h / 2
            or ratio < 2
            or bottom <= self.initial_bottom
            or travel > 1.85 * (ratio - 1)
        ):
            return
        x, y, ow, oh = self.box
        if y < 0:
            return
        area = np.s_[round(y) : round(y + oh), round(x) : round(x + ow)]
        warped = cv2.warpAffine(
            cur, mat, (384, 216), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        ref = self.gray[area]
        if (
            ref.size == 0
            or ref.std() < 4
            or cv2.matchTemplate(warped[area], ref, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.7
        ):
            return
        return StopProjection(
            float(u), round(bottom), float(ratio), float(travel / (ratio - 1))
        )

    def _fit(self, cur, shift):
        x, y, w, h = self.box
        mask = np.zeros_like(cur)
        mask[max(0, round(y)) : round(y + h), round(x) : round(x + w)] = 255
        pts = cv2.goodFeaturesToTrack(self.gray, 60, 0.015, 2, mask=mask)
        if pts is None or len(pts) < 6:
            return
        out, keep = bidirectional_flow(self.gray, cur, pts, 15, shift)
        if keep.sum() < 6:
            return
        mat, support = cv2.estimateAffinePartial2D(
            pts[keep], out[keep], ransacReprojThreshold=2
        )
        if mat is None or support is None:
            return
        scale = np.linalg.norm(mat[0, :2])
        u, v = mat @ [x + w / 2, y + h / 2, 1]
        if not (
            0.83 <= scale <= 1.48
            and abs(mat[1, 0]) < 0.22
            and abs(u - x - w / 2 - shift)
            < (max(12, abs(shift) * 0.45) if shift else max(14, 0.9 * w))
            and abs(v - y - h / 2) < max(12, 0.55 * h)
        ):
            return
        w, h = w * scale, h * scale
        if not (w / 2 < u < 280 - w / 2 and 0 < v < 216 and v + h / 2 < 216):
            return
        inliers = int(support.sum())
        return mat, u, v, w, h, pts, keep, inliers

    def update(self, stamp, jpeg, *, shift=0):
        self.review_on_loss = False
        if self.lost:
            return
        self.lost = True
        if self.stamp is not None and not 0 < stamp - self.stamp <= 1.1:
            return
        cur = self.decode(jpeg)
        if cur is None:
            return
        fit = self._fit(cur, shift)
        if fit is None:
            return
        mat, u, v, w, h, pts, keep, inliers = fit
        if inliers < max(6, 0.5 * len(pts)):
            # Occlusion can break LK just before the usual near threshold.
            # Never steer from a rejected transform or revive the lost track.
            self.review_on_loss = bool(
                self.count >= 4
                and inliers >= max(16, 0.4 * len(pts), 0.5 * keep.sum())
                and self.box[3] >= 1.7 * self.initial_height
                and self.box[1] + self.box[3] >= 130
                and h > self.box[3]
                and h >= 2 * self.initial_height
                and v + h / 2 >= 134
            )
            return
        self.gray, self.stamp, self.lost = cur, stamp, False
        self.box = np.array([u - w / 2, v - h / 2, w, h])
        self.count += 1
        # Tall targets may leave the top of the image before doubling.
        # This is a braking/review trigger, never sufficient to certify arrival.
        cropped = (
            self.count >= 6
            and v - h / 2 <= 0
            and h >= max(144, self.initial_height * 1.5)
            and v + h / 2 >= 140
        )
        # Account for motion between predictions. Extrapolate only a single
        # conservative frame from sustained expansion and downward motion.
        self.extents = self.extents[-2:] + [(float(h), float(v + h / 2))]
        forecast = False
        if len(self.extents) == 3 and self.count >= 6 and h >= 2 * self.initial_height:
            (ha, a), (hb, b), (hc, c) = self.extents
            forecast = (
                ha < hb < hc
                and a < b < c
                and c - self.initial_bottom >= 16
                and c + min(c - b, b - a, 8) >= 134
            )
        self.near = bool(
            cropped
            or forecast
            or (self.count >= 4 and h >= self.initial_height * 2 and v + h / 2 >= 134)
        )
        return float(u)
