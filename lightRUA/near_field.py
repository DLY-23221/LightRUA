"""Independent AS2-W front camera risk signal. No metric range or free-space claims."""

import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

MAX_AGE = 0.32
MODEL = Path(__file__).resolve().parent / ".runtime/models/depth-v2-small-u8.onnx"


@dataclass(frozen=True)
class Reading:
    level: str
    side: str = ""
    profile: tuple = ()
    stamp: float = 0.0
    timing: dict | None = field(default=None, compare=False, repr=False)
    sequence: int = field(default=0, compare=False)


def stop_jpeg(camera, stamp):
    """Look up a single exposure in Camera's existing ring, never a substitute."""
    if not stamp or getattr(camera, "lock", None) is None:
        return
    with camera.lock:
        for captured, jpeg in reversed(camera.frames):
            if captured == stamp:
                return bytes(jpeg)


def _elapsed_ms(now, started):
    if started is not None:
        return round((now - started) * 1000, 2)


def timing_snapshot(
    now,
    *,
    camera=None,
    exposure=None,
    submitted=None,
    inflight=None,
    inference=None,
    queue=None,
):
    """Only scalar timestamps, always sampled at the controller's decision."""
    return dict(
        sampled_at=now,
        camera_age_ms=_elapsed_ms(now, camera),
        front_age_ms=_elapsed_ms(now, exposure),
        last_submit_at=submitted,
        inflight_ms=_elapsed_ms(now, inflight),
        inference_ms=inference,
        queue_ms=queue,
    )


def assess(depth):
    """Look for a loss of floor gradient, ignoring the AS2-W bracket on the right.

    The network returns relative inverse depth. Compare two vertical bands
    within each tile of one exposure, never across frames or against metres.
    """
    if depth.shape != (140, 252) or not np.isfinite(depth).all():
        raise ValueError("invalid depth")

    def band(top, bottom):
        return np.median(depth[top:bottom, 50:180].reshape(-1, 13, 10), axis=(0, 2))

    foot = band(122, 138)
    if (foot <= 0).any():
        raise ValueError("missing floor reference")
    gap = 1 - band(60, 97) / foot
    flat = gap < 0.12
    # Adjacent tiles intersect the central corridor. Keep narrow/edge
    # evidence as caution even when there is no central obstruction.
    if np.any(flat[3:10] & flat[4:11]):
        level = "stop"
    elif flat.any() or np.count_nonzero(gap[3:11] < 0.25) >= 2:
        level = "slow"
    else:
        level = "open"
    left, right = np.mean(gap[:5]), np.mean(gap[8:])
    side = "" if abs(left - right) < 0.1 else "left" if left < right else "right"
    return Reading(level, side, tuple(round(float(x), 2) for x in gap))


def into_near_flank(reading, speed):
    """Current side and depth tiles only. A previous landmark has no depth."""
    if (
        not reading or reading.level != "slow"
        or reading.side not in ("left", "right")
        or len(reading.profile) != 13 or speed[0] < 0.1
    ):
        return False
    sign = 1 if reading.side == "left" else -1
    flank = reading.profile[:5] if sign > 0 else reading.profile[8:]
    return min(flank) < 0.12 and sign * speed[2] > 0.16


def flank_view(reading, speed, pred):
    """Request a new *view* if the blind search is steering into the near flank."""
    path = pred.get("waypoints")
    if (
        not into_near_flank(reading, speed)
        or pred.get("visible")
        or pred.get("opos")
        or not path
    ):
        return
    sign = 1 if reading.side == "left" else -1
    opposite = reading.profile[7:12] if sign > 0 else reading.profile[3:8]
    if min(opposite) < 0.25:
        return
    if sign * path[-1][1] > 0.18:
        return -20 * sign


def caution(speed, reading, path):
    """Follow an already predicted bend away from a flank a little earlier.
    No pure lateral/backward manoeuvre inferred from monocular disparity.
    """
    vx, vy, w = [0.45 * v for v in speed]
    if (
        reading.level != "slow"
        or not path
        or len(path) < 5
        or vx < 0.08
        or not reading.side
        or len(reading.profile) != 13
    ):
        return [vx, vy, w]
    away = 1 if reading.side == "right" else -1
    lane = reading.profile[3:8] if away > 0 else reading.profile[7:12]
    if min(lane) < 0.25 or abs(w) > 0.24 or away * w < -0.035 or away * vy < -0.015:
        return [vx, vy, w]
    offsets = [away * y / x for x, y, _ in path[len(path) // 2 :] if x > 0.25]
    if len(offsets) < 3 or min(offsets) < 0.06:
        return [vx, vy, w]
    # Conserve translational magnitude, cap the deflection to the front
    # sector and never amplify the model's peak curvature.
    side = min(0.22, min(offsets)) * vx
    if away * vy >= side:
        return [vx, vy, w]
    return [min(vx, max(0.0, vx * vx + vy * vy - side * side) ** 0.5), away * side, w]


def engine():
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(MODEL), opt, providers=["CPUExecutionProvider"])


def infer(model, jpeg):
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or abs(bgr.shape[1] / bgr.shape[0] - 16 / 9) > 0.06:
        raise ValueError("unexpected camera geometry")
    im = cv2.resize(bgr, (252, 140))
    x = (
        ((im[:, :, ::-1] / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
        .transpose(2, 0, 1)[None]
        .astype("f")
    )
    return assess(model.run(None, {model.get_inputs()[0].name: x})[0].squeeze())


class Monitor:
    """One pending frame. Inference never holds the camera or motor lock."""

    def __init__(self):
        self.condition = threading.Condition()
        self.closed = False
        self.pending = None
        self.latest = Reading("unavailable")
        self._clear = deque(maxlen=12)
        self._continuous_since = None
        self.last_stop = -float("inf")
        self.camera_stamp = self.last_submit_at = self.inflight = None
        self.inference_ms = self.queue_ms = None

    def start(self):
        threading.Thread(target=self._run, name="front-depth", daemon=True).start()

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self._interrupt()
            self.condition.notify_all()

    def submit(self, stamp, jpeg):
        with self.condition:
            if not self.closed:
                # Camera.put submits every accepted exposure while holding its
                # lock. This gives read() the frame stamp without lock inversion.
                self.camera_stamp = stamp
                self.last_submit_at = time.monotonic()
                self.pending = (stamp, jpeg)
                self.condition.notify()

    def _interrupt(self):
        self._clear.clear()
        self._continuous_since = None

    def publish(self, stamp, r, *, inference_ms=None, queue_ms=None, ready_at=None):
        with self.condition:
            self.inflight = None
            if self.closed or stamp <= self.latest.stamp:
                return
            # A late inference can leave a gap even if two exposure stamps
            # are close and the controller did not poll in the meantime.
            ready = stamp if ready_at is None else ready_at
            if ready - self.latest.stamp >= MAX_AGE:
                self._interrupt()
            level = r.level
            if r.level == "stop":
                self.last_stop = stamp
            elif r.level in ("open", "slow") and stamp - self.last_stop < 0.2:
                level = "stop"
            self.latest = Reading(
                level, r.side, r.profile, stamp, sequence=self.latest.sequence + 1
            )
            self.inference_ms = inference_ms
            self.queue_ms = queue_ms
            if (
                level not in ("open", "slow", "stop")
                or not 0 <= ready - stamp < MAX_AGE
            ):
                self._interrupt()
                return
            if self._continuous_since is None:
                self._continuous_since = stamp
            if level == "open":
                self._clear.append(self.latest)
            else:
                self._clear.clear()

    def clear_samples(self, after, now, count=3, *, since=None):
        """Return a fresh open suffix after settling, optionally proving continuity
        from the brake exposure. Polling and pending frames never add evidence.
        """
        with self.condition:
            if self.closed or not self.latest.stamp:
                return ()
            if not 0 <= now - self.latest.stamp < MAX_AGE:
                self._interrupt()
                return ()
            if not 0 < count <= len(self._clear):
                return ()
            if (
                since is not None
                and not self._continuous_since <= since <= self.latest.stamp
            ):
                return ()
            first = self._clear[-count].stamp
            if not (first > after and now - first < MAX_AGE):
                return ()
            return tuple(self._clear)[-count:]

    def open_through(self, sequence, now):
        """A previously accepted open sample must still belong to this open streak."""
        with self.condition:
            if self.read(now).level != "open" or not self._clear:
                return None
            if self._clear[0].sequence <= sequence <= self.latest.sequence:
                return self.latest.stamp

    def read(self, now):
        with self.condition:
            r = self.latest
            if self.closed or not r.stamp:
                rejected = Reading("unavailable")
            elif not 0 <= now - r.stamp < MAX_AGE:
                self._interrupt()
                rejected = Reading("stale", stamp=r.stamp)
            elif r.level in ("open", "slow"):
                return r
            else:
                rejected = r
            # A model initialization failure has no associated exposure.
            timing = timing_snapshot(
                now,
                camera=self.camera_stamp,
                exposure=r.stamp if r.stamp and r.level != "model_error" else None,
                submitted=self.last_submit_at,
                inflight=self.inflight,
                inference=self.inference_ms,
                queue=self.queue_ms,
            )
            return replace(rejected, timing=timing, sequence=r.sequence)

    def _run(self):
        try:
            model = engine()
        except Exception as exc:
            self.publish(time.monotonic(), Reading("model_error", type(exc).__name__))
            return
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                if self.closed:
                    return
                stamp, jpeg = self.pending
                self.pending = None
                self.inflight = started = time.monotonic()
                queue_ms = _elapsed_ms(started, self.last_submit_at)
            try:
                result = infer(model, jpeg)
            except Exception as exc:
                result = Reading("invalid", type(exc).__name__)
            finished = time.monotonic()
            self.publish(
                stamp,
                result,
                inference_ms=_elapsed_ms(finished, started),
                queue_ms=queue_ms,
                ready_at=finished,
            )
