"""LocalCourse tracks flexible navigation. StraightCourse is an offline comparison."""

import math
import re

from odometry import wrap
from trail import HomeGuide, Pose


def direct(instruction):
    """Positive, single straight leg only. Never infer this from a future subtask."""
    return bool(
        re.match(
            r"^\s*(?:walk|go|move|proceed|head|continue|drive)\s+(?:straight\b|directly (?:ahead|forward)\b)",
            instruction,
            re.I,
        )
        and not re.search(
            r"\b(?:left|right|turn\w*|rotat\w*|bend\w*|around|avoid\w*|bypass\w*|veer\w*|sidestep\w*|diagonal\w*|curve\w*|backward\w*)\b",
            instruction,
            re.I,
        )
    )


def forward_approach(instruction):
    """A side in a landmark description is not an instruction to pivot."""
    normalized = re.sub(
        r"\b(?:on|to) (?:the |your |our )?(?:left|right)\b",
        "",
        instruction,
        flags=re.I,
    )
    return direct(re.sub(r"\bturning (?:space|room)\b", "", normalized, flags=re.I))


def gradual_arc(path):
    """Require several forward samples before a bend, with no hook or reversal."""
    if len(path) < 6:
        return False
    near = path[:4]
    if near[-1][0] < 0.32 or any(abs(y) > 0.22 * near[-1][0] for _, y, _ in near):
        return False
    # A smooth arc differs from a planned sidestep or U-turn. Check local
    # tangents, not just the final displacement divided by forward reach.
    for a, b in zip(path, path[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx < 0 or abs(dy) > dx or abs(b[2]) > math.pi / 4:
            return False
    return True


class StraightCourse:
    """One segment only. A contradictory prediction asks for another observation."""

    def __init__(self):
        self.origin = None
        self.arc_path = None
        self.mode = "直行纠偏"

    def command(self, pred, row, guide=None):
        if pred["stop"]:
            return [0, 0, 0]
        path = pred["waypoints"]
        vx, vy, omega = pred["speed"]
        # Do not turn a pivot, sidestep, reversal or planned detour into a forward step.
        # A pure rotation from the model can have a few mm of translation noise.
        reach = path[-1][0]
        if (
            vx <= 0
            or vx < abs(vy)
            or vx < 0.18 * abs(omega)
            or reach <= 0
            or any(x < 0 for x, _, _ in path)
            or any(b[0] < a[0] - 0.02 for a, b in zip(path, path[1:]))
        ):
            return None
        bend = any(abs(y) > 0.22 * reach for _, y, _ in path)
        if bend and not gradual_arc(path):
            return None
        self.mode = "路线纠偏" if guide else "弧线接近" if bend else "直行纠偏"
        # Fit y = slope*x through the camera origin. Distant points outweigh the
        # first 100 ms, whose heading often reverses within the same prediction.
        bearing = math.atan2(
            sum(x * y for x, y, _ in path), sum(x * x for x, _, _ in path)
        )
        if guide is not None:
            if row is None:
                return None
            pose = Pose.from_row(row)
            target = guide.lookahead(pose)
            error = wrap(math.atan2(target.y - pose.y, target.x - pose.x) - pose.yaw)
            if abs(error) > math.radians(55) or pose.distance(target) < 0.01:
                return None
            # Pure pursuit in the body frame. The recorded line anchors the
            # heading; the current camera prediction contributes a small bias.
            curvature = 2 * math.sin(error) / max(1.0, pose.distance(target))
            return [vx, 0.0, round(vx * (curvature + 0.55 * bearing), 4)]
        if bend:
            # Follow the near arc at the original pace. Never replay the
            # entire horizon or drag a curving approach back to its old line.
            x, y, _ = path[5]
            self.origin = None
            if row is not None:
                # Keep the same target in the odometry frame between inferences.
                if path is not self.arc_path:
                    self.arc_path = path
                    a = row["yaw"]
                    self.arc_goal = (
                        row["x"] + math.cos(a) * x - math.sin(a) * y,
                        row["y"] + math.sin(a) * x + math.cos(a) * y,
                    )
                dx, dy = self.arc_goal[0] - row["x"], self.arc_goal[1] - row["y"]
                a = row["yaw"]
                x, y = (
                    dx * math.cos(a) + dy * math.sin(a),
                    dy * math.cos(a) - dx * math.sin(a),
                )
                if x < 0.25 or abs(y) > x:
                    return None
            return [vx, 0.0, round(vx * 2 * y / (x * x + y * y), 4)]
        yaw = side = 0.0
        if row is not None:
            if self.origin is None:
                self.origin = row
            a = self.origin["yaw"]
            yaw = wrap(row["yaw"] - a)
            side = math.cos(a) * (row["y"] - self.origin["y"]) - math.sin(a) * (
                row["x"] - self.origin["x"]
            )
        # Aim at the original line 1 m ahead. Scale angular response with
        # forward speed so that a slowing approach does not become a pivot.
        correction = vx * (0.55 * bearing - 2.2 * (yaw + math.atan2(side, 1.0)))
        return [vx, 0.0, round(correction, 4)]


def sustained_bend(path, vx, vy, w):
    """Detect a brief opposite impulse on a forward arc, never a pivot or bypass."""
    if len(path) < 8 or abs(path[0][2]) < 0.07 or w * vy <= 0:
        return
    sign = math.copysign(1, w)
    # Require early heading reversal, tiny initial displacement and agreement
    # of both lateral progress and heading throughout the remaining turn.
    if max(sign * y for _, y, _ in path) > 0.05 or path[5][0] < 0.45:
        return
    if any(
        sign * h > -0.06 or sign * (y - prev[1]) >= 0
        for prev, (_, y, h) in zip(path[1:], path[2:])
    ):
        return
    x, y, h = path[5]
    if sign * y >= -0.025 or sign * path[-1][1] > -0.08 * path[-1][0]:
        return
    # Average motion over the near arc, using actual scaled forward velocity.
    return vx * y / x, vx * h / x


def upcoming_curve(path, vx, w):
    """Use the near, coherent arc even if the end of the plan stops or pivots."""
    if len(path) < 5 or abs(w) > 0.09:
        return
    x, y, h = path[4]
    if x < 0.36 or abs(y) > 0.42 * x or not 0.08 <= abs(h) <= 0.60:
        return
    sign = math.copysign(1, h)
    if sign * y < 0.04 * x or sign * w < -0.02:
        return
    for a, b in zip(path, path[1:5]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if (
            dx <= 0
            or abs(dy) > dx
            or sign * dy < -0.01
            or sign * (b[2] - a[2]) < -0.025
        ):
            return
    return vx * h / x


class LocalCourse:
    """Track the predicted arc and reconcile conflicting launch headings."""

    def __init__(self):
        self.path = None
        self.refresh = False
        self.mode = "局部轨迹"
        self.launch = None
        self.launched = False
        self.previous_arc = None
        self.attenuation = 1.0

    def damp(self, path, row, vy, w, bend):
        # Filter only opposite, small successive pulses. Feedback sees the
        # same scale for the entire prediction, without recursive averaging.
        if path is not self.path:
            old = self.previous_arc
            self.attenuation = 1.0
            stamp = row.get("t")
            self.previous_arc = None
            if (
                not bend
                and stamp is not None
                and abs(w) <= 0.4
                and abs(vy) <= 0.09
                and abs(path[-1][1]) < 0.18
            ):
                if old and 0 < stamp - old[0] <= 0.65 and w * old[1] < 0:
                    self.attenuation = 0.6
                self.previous_arc = stamp, w, vy
                self.damp_side = bool(old and vy * old[2] < 0)
        if self.attenuation < 1:
            self.mode = "交替转向平滑"
            return vy * self.attenuation if self.damp_side else vy, w * self.attenuation
        return vy, w

    def command(self, pred, row, guide=None):
        self.refresh = False
        if pred["stop"]:
            self.previous_arc = self.path = None
            return [0.0, 0.0, 0.0]
        path = pred["waypoints"]
        vx, vy, w = pred["speed"]
        if row and not self.launched:
            pose = Pose.from_row(row)
            self.launch = self.launch or pose
            sign = math.copysign(1, w)
            # A near-stationary first 100 ms can disagree with the entire
            # subsequent arc. Do not integrate that same pivot on every reply.
            if pose.distance(self.launch) >= 0.5:
                self.launched = True
            elif (
                abs(w) >= 0.6
                and math.hypot(vx, vy) < 0.08
                and len(path) >= 6
                and path[3][0] > 0.25
                and path[-1][0] >= 0.65
                and sign * path[-1][1] <= 0.25 * path[-1][0]
                and sign * path[-1][2] <= 0.1
            ):
                self.previous_arc = self.path = None
                # A known bend can independently support the initial turn.
                if guide is not None:
                    target = guide.lookahead(pose)
                    bearing = math.atan2(target.y - pose.y, target.x - pose.x)
                    if pose.distance(target) > 0.1 and sign * wrap(
                        bearing - pose.yaw
                    ) >= abs(path[0][2]):
                        self.mode = "路线支持转向"
                        return pred["speed"]
                turned = max(0.0, sign * wrap(pose.yaw - self.launch.yaw))
                remaining = max(0.0, sign * path[3][2] - turned)
                self.mode = "起步转向平滑"
                return [vx, vy, round(sign * min(abs(w) / 4, remaining * 0.3 / 0.4), 4)]
        curve = upcoming_curve(path, vx, w) if row and vx > abs(vy) else None
        if (
            not row
            or vx <= abs(vy)
            or vx <= 0.18 * abs(w)
            or (curve is None and not gradual_arc(path))
        ):
            self.previous_arc = self.path = None
            self.mode = "单次模型动作"
            return pred["speed"]
        self.mode = "局部轨迹反馈"
        self.refresh = True
        pose = Pose.from_row(row)
        bend = sustained_bend(path, vx, vy, w)
        if bend:
            vy, w = bend
            self.mode = "近段转向融合"
        elif curve is not None:
            w = 0.3 * w + 0.7 * curve
            self.mode = "近段转向融合"
        # On known routes, blend pure pursuit into a forward arc only. Keep
        # the lateral component, and defer to the model for off-axis turns.
        # HOME supplies a bearing, not a corridor. A local bend may be a bypass.
        homing = isinstance(guide, HomeGuide)
        bypass = bend or curve is not None or abs(w) >= 0.1 or abs(path[4][2]) >= 0.15
        if guide is not None and not (homing and bypass):
            target = guide.lookahead(pose)
            error = wrap(math.atan2(target.y - pose.y, target.x - pose.x) - pose.yaw)
            distance = pose.distance(target)
            if distance > 0.01 and abs(error) < math.radians(55):
                self.mode = "路线前瞻与局部轨迹"
                pursuit = 2 * vx * math.sin(error) / max(1.0, distance)
                w = 0.5 * (w + pursuit)
        vy, w = self.damp(path, row, vy, w, bend or curve)
        # A fresh visual ray is paired to the capture pose, not the delayed
        # inference pose. Only bias a mild forward arc. Never synthesize travel.
        target = pred.get("target_yaw") if guide is None else None
        if target is not None and abs(w) < 0.24 and abs(vy) < 0.35 * vx and not bend:
            error = wrap(target - pose.yaw)
            if abs(error) <= math.radians(35) and (
                abs(path[4][2]) < 0.18 or error * path[4][2] >= 0
            ):
                self.mode = "行进中对准地标"
                # Fade back to the model as it commits to a stronger bend.
                weight = min(1.0, (0.24 - abs(w)) / 0.10)
                w += weight * (1.65 * vx * math.sin(error) - 0.45 * w)
                if path is not self.path:
                    self.origin = pose
                    self.path = path
                if pose.distance(self.origin) >= path[4][0]:
                    return None
                return [vx, vy, round(w, 4)]
        if self.path is not path:
            self.path = path
            self.origin = pose
            return (
                [vx, vy, round(w, 4)]
                if guide is not None
                or bend
                or curve is not None
                or self.attenuation < 1
                else pred["speed"]
            )
        # Compare at measured longitudinal progress, not model time. At 0.3x
        # several feedback updates can fall inside one predicted interval.
        a = self.origin
        dx, dy = pose.x - a.x, pose.y - a.y
        x = dx * math.cos(a.yaw) + dy * math.sin(a.yaw)
        y = dy * math.cos(a.yaw) - dx * math.sin(a.yaw)
        if x >= (path[4][0] if curve is not None else path[-1][0]):
            return None
        if bend and x < path[5][0]:
            # Feedback must track the same arc, not pull back to the discarded impulse.
            k = max(0, x) / path[5][0]
            err = wrap(a.yaw + k * path[5][2] - pose.yaw)
            return [vx, vy, round(w + vx * (2 * math.sin(err) + k * path[5][1] - y), 4)]
        x0 = y0 = h0 = 0.0
        for x1, y1, h1 in path:
            if x1 > max(x, 0):
                k = (max(0, x) - x0) / (x1 - x0)
                side = y0 + k * (y1 - y0) - y
                err = wrap(a.yaw + h0 + k * wrap(h1 - h0) - pose.yaw)
                return [vx, vy, round(w + vx * (2 * math.sin(err) + side), 4)]
            x0, y0, h0 = x1, y1, h1
        return None


class ContinuousCourse(LocalCourse):
    """Reconcile a new forward arc with capture-time odometry, never queue velocities."""

    def __init__(self):
        super().__init__()
        self.last_command = None

    def discard(self):
        self.last_command = self.path = self.previous_arc = None
        self.refresh = False
        self.attenuation = 1.0

    def command(self, pred, row, guide=None):
        if pred["stop"]:
            self.__init__()
            return [0.0, 0.0, 0.0]
        path = pred["waypoints"]
        new = path is not self.path
        speed = super().command(pred, row, guide)
        # A one-token pivot followed immediately by a forward, unwinding
        # arc is often held for a full inference. Average only its turn;
        # never turn a near-stationary prediction into forward motion.
        if (
            speed
            and row
            and self.mode == "单次模型动作"
            and len(path) >= 5
            and math.hypot(*speed[:2]) < 0.025
            and abs(speed[2]) > 0.65
            and path[1][0] > 0.09
            and path[3][0] > 0.34
            and abs(path[1][2]) <= abs(path[0][2]) + 0.06
            and path[4][2] * math.copysign(1, speed[2]) < abs(path[0][2]) - 0.08
            and not pred.get("apos_state") in ("rot_left", "rot_right")
        ):
            self.mode = "短转向融合"
            vx, vy, w = speed
            heading = sum(h for x, y, h in path[:3]) / 3
            speed = [
                vx,
                vy,
                round(
                    math.copysign(
                        min(abs(w), max(0.0, heading * math.copysign(1, w))), w
                    ),
                    4,
                ),
            ]
        if not self.refresh or speed is None or not row or "t" not in row:
            self.last_command = None
            return speed
        capture = pred.get("capture_pose")
        if new and capture is not None:
            # Same coordinate frame as the image. Project before using even
            # the first command, which may arrive several feedback ticks late.
            # A large pivot during inference makes lateral residuals in the
            # old camera frame unreliable. Retain longitudinal progress,
            # soften heading feedback relative to the new prediction.
            self.origin = capture
            speed = super().command(pred, row, guide)
            if speed is None:
                self.last_command = None
                return None
        vx, vy, w = speed
        origin = self.origin
        pose = Pose.from_row(row)
        along = (pose.x - origin.x) * math.cos(origin.yaw) + (
            pose.y - origin.y
        ) * math.sin(origin.yaw)
        if self.mode == "局部轨迹反馈" and gradual_arc(path) and vx > 0:
            # Average the local tangent change over a short forward window.
            # Waypoint time is model time. Use observed progress at the deployed pace.
            knots = [(0.0, 0.0)] + [(x, h) for x, _, h in path]

            def heading(x):
                for (a, h), (b, k) in zip(knots, knots[1:]):
                    if b > x:
                        return h + wrap(k - h) * max(0, x - a) / (b - a)
                return knots[-1][1]

            x = max(0.0, along)
            end = min(knots[-1][0], x + min(0.42, vx))
            if end - x > 0.08:
                curve = vx * wrap(heading(end) - heading(x)) / (end - x)
                raw = pred["speed"][2]
                if abs(curve) <= 0.95 and raw * curve >= 0:
                    w += 0.55 * (curve - raw)
        if capture is not None and self.mode == "局部轨迹反馈":
            raw = pred["speed"][2]
            w = raw + max(-0.16, min(0.16, w - raw))
        # Only forward, compatible arcs may share a transition. Avoid pulling
        # velocity into STOP, pivot, braking, reversal or a new episode.
        last = self.last_command
        now = row["t"]
        if last and 0 < now - last[0] <= 0.65 and vx > 0.05 and last[1] > 0.05:
            dt = min(now - last[0], 0.1)

            def slew(old, target, rate):
                return old + max(-rate * dt, min(rate * dt, target - old))

            if (
                abs(w) < 0.65
                and abs(last[3]) < 0.65
                and abs(vy) < 0.15
                and abs(last[2]) < 0.15
            ):
                # Light filtering at the odometry rate suppresses repeated
                # small sign changes without integrating stale commands.
                w = slew(
                    last[3], last[3] + (w - last[3]) * (1 - math.exp(-dt / 0.065)), 2.4
                )
                vy = slew(last[2], vy, 0.85)
                vx = min(vx, last[1] + dt * 1.2)
        self.last_command = now, vx, vy, w
        return [round(v, 4) for v in (vx, vy, w)]
