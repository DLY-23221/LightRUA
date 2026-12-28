"""Per-run evidence, progress and skill handoffs. No actuator or model access."""

from collections import deque
import math
import copy
import threading
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple


class Candidates:
    def __init__(self):
        self.views = {}

    def note(self, key, stamp, identity, ray, rejection, pose=None):
        history = self.views.setdefault(key, deque(maxlen=12))
        if history and stamp <= history[-1]["stamp"]:
            return
        # Candidate numbers are local to this goal and odometry epoch. Never
        # associate two same-name objects across widely separated sightlines.
        cid = history[-1]["serial"] + 1 if history else 1
        serial = cid
        if identity:
            for prior in reversed(history):
                if identity != prior["identity"]:
                    continue
                if (
                    pose
                    and prior["pose"]
                    and ray is not None
                    and prior["ray"] is not None
                ):
                    if (
                        math.hypot(
                            prior["pose"]["x"] - pose.x, prior["pose"]["y"] - pose.y
                        )
                        > 0.55
                        or abs(math.remainder(prior["ray"] - ray, math.tau)) > 0.30
                    ):
                        continue
                elif prior["ray"] != ray or prior["pose"] or pose:
                    continue
                cid = prior["candidate_id"]
                break
        history.append(
            dict(
                stamp=stamp,
                identity=identity,
                ray=ray,
                pose=vars(pose).copy() if pose else None,
                rejected=rejection,
                serial=serial,
                candidate_id=cid if identity else None,
            )
        )

    def direction(self, key, pose):
        rays = []
        for row in self.summary(key)["options"]:
            old = row["pose"]
            if (
                old
                and row["ray"] is not None
                and math.hypot(old["x"] - pose.x, old["y"] - pose.y) <= 0.55
            ):
                rays.append(row["ray"])
        if not rays or any(
            abs(math.remainder(r - rays[0], math.tau)) > 0.30 for r in rays
        ):
            return None
        return math.degrees(math.remainder(rays[0] - pose.yaw, math.tau))

    def summary(self, key):
        rows = self.views.get(key, ())
        needed, valid = {}, {}
        for row in rows:
            cid = row["candidate_id"]
            if cid is None:
                continue
            if row["rejected"]:
                valid.pop(cid, None)
                needed[cid] = 2
            else:
                needed[cid] = max(0, needed.get(cid, 1) - 1)
                if not needed[cid]:
                    valid[cid] = row
        options = sorted(valid.values(), key=lambda r: r["stamp"], reverse=True)
        return dict(
            best=options[0] if options else None,
            options=options,
            rejected=[r for r in rows if r["rejected"]][-3:],
        )


class ObservationWindow:
    """Moving-camera rays for a single uninterrupted, measured visual track."""

    def __init__(self):
        self.key = self.best = self.xy = self.last = None
        self.source = None
        self.rays = deque(maxlen=10)

    def interrupt(self):
        # Remember the useful camera position but never triangulate across tracks.
        self.rays.clear()
        self.xy = self.last = None

    def add(self, key, stamp, pose, x, height, *, source=None):
        from exploration import bearing
        from spatial import intersect

        if key != self.key:
            self.__init__()
            self.key = key
        if self.last is not None:
            if stamp <= self.last:
                return
            if stamp - self.last > 1.1 or self.source != source:
                self.rays.clear()
                self.xy = None
        if self.source != source:
            # Heights on two different supports cannot rank observer quality.
            self.best = None
            self.source = source
        self.last = stamp
        if not pose or not height or not 0 < x < 1000:
            return
        score = height * (1 - abs(x - 500) / 1000)
        if self.best is None or score >= self.best[0]:
            self.best = score, pose, bearing(pose, x)
        if self.rays and math.dist(self.rays[-1][:2], (pose.x, pose.y)) < 0.22:
            return
        self.rays.append((pose.x, pose.y, bearing(pose, x)))
        hit = intersect(list(self.rays))
        if hit:
            self.xy = tuple(hit[0])
        elif len(self.rays) >= 3:
            self.xy = None

    def estimate(self, key, stamp=None):
        if stamp is not None and (
            self.last is None or not 0 <= stamp - self.last <= 1.1
        ):
            return None
        return self.xy if key == self.key else None

    def look_at(self, key):
        if self.best and self.key == key:
            return self.best[1], self.best[2]

    def observer(self, key):
        if self.best and self.key == key:
            p = self.best[1]
            return p.x, p.y


def stop_feedback(rows, requested):
    """Measured drift after a zero command. Confirmation delay is not braking time."""
    if not rows or rows[-1]["t"] <= requested:
        return
    start = min(rows, key=lambda r: abs(r["t"] - requested))
    end = rows[-1]
    if abs(start["t"] - requested) > 0.10 or start.get("speed") is None:
        return
    drift = math.hypot(end["x"] - start["x"], end["y"] - start["y"])
    speed = start["speed"]
    seconds = (
        drift / speed
        if speed > 0.12
        and abs(math.remainder(end["yaw"] - start["yaw"], math.tau)) < 0.20
        else None
    )
    return dict(
        drift_m=round(drift, 3),
        speed_mps=round(speed, 3),
        equivalent_s=round(seconds, 3)
        if seconds is not None and seconds <= 0.8
        else None,
    )


class SearchProgress:
    """Detect detours without target evidence, independently of metric localization."""

    def __init__(self):
        self.samples = deque(maxlen=48)
        self.evidence = {}
        self.coverage = {}
        self.overlap = 0
        self.visible = 0

    def update(self, stamp, pose, seen, *, overlap=False, axis=None):
        self.evidence = {}
        self.coverage = dict(state="pixel_seen" if seen else "sampling")
        if not pose or (self.samples and not 0 < stamp - self.samples[-1][0] <= 1.25):
            self.samples.clear()
            self.visible = self.overlap = 0
        if not pose:
            return False
        self.overlap = self.overlap + 1 if overlap and not seen else 0
        self.visible = self.visible + 1 if seen else 0
        self.samples.append((stamp, pose, seen))
        if seen:
            if self.visible >= 2:
                self.samples.clear()
            return False
        if len(self.samples) < 6:
            return False
        rows = list(self.samples)
        travel = sum(a.distance(b) for (_, a, _), (_, b, _) in zip(rows, rows[1:]))
        yaw = sum(
            abs(math.remainder(b.yaw - a.yaw, math.tau))
            for (_, a, _), (_, b, _) in zip(rows, rows[1:])
        )
        net = rows[0][1].distance(pose)
        self.coverage = dict(
            state="revisiting"
            if self.overlap >= 5
            else "sweeping"
            if net < 0.45 and yaw >= 0.42
            else "surveying"
            if net >= 0.45
            else "sampling",
            displacement_m=round(net, 2),
            length_m=round(travel, 2),
            rotation_deg=round(math.degrees(yaw)),
        )
        # A scan prior is not a waypoint. Use only net displacement while
        # blind, so an in-place sweep or bending toward the cue is unaffected.
        if axis is not None and net >= 0.85 and not any(r[2] for r in rows):
            along = (pose.x - rows[0][1].x) * math.cos(axis) + (
                pose.y - rows[0][1].y
            ) * math.sin(axis)
            if along < 0.25 * net and math.cos(pose.yaw - axis) < 0.35:
                self.evidence = dict(
                    reason="leaving_bearing",
                    displacement_m=round(net, 2),
                    projected_m=round(along, 2),
                    length_m=round(travel, 2),
                )
                return True
        # Straight transit and an initial orientation scan are not failures.
        # Significant angular travel with redundant translation merits a new view.
        redundant = (
            travel > 2 and yaw > math.pi and travel - net > max(0.85, 0.2 * travel)
        )
        # Reacquire after travelling into a different viewing sector, even if
        # no depth or candidate has ever been available for range monitoring.
        sector = abs(math.remainder(pose.yaw - rows[0][1].yaw, math.tau))
        revisiting = self.overlap >= 5 and rows[-5][1].distance(pose) > 0.5
        # One full camera sweep without a sighting. Do not interrupt a
        # requested turn, a tracked target or a moving bend.
        spin = net < 0.45 and yaw >= math.tau and not any(r[2] for r in rows)
        if (
            not spin
            and not revisiting
            and not redundant
            and not (travel > 3 and net > 2 and sector > math.radians(25))
        ):
            return False
        self.evidence = dict(
            reason="blind_rotation"
            if spin
            else "repeated_view"
            if revisiting
            else "detour"
            if redundant
            else "new_sector",
            length_m=round(travel, 2),
            displacement_m=round(net, 2),
            change_deg=round(math.degrees(sector)),
            rotation_deg=round(math.degrees(yaw)),
        )
        return True


class VisualRange:
    """Segment-local range for progress only. Never used as a waypoint or visit."""

    def __init__(self):
        self.rows = deque(maxlen=9)
        self.reason = "no_pixel"

    def update(self, stamp, pose, pixel, height):
        from exploration import bearing
        from spatial import intersect

        if not pixel or not (0 < pixel[0] < 1000 and 0 < pixel[1] < 1000):
            self.rows.clear()
            self.reason = "no_pixel"
            return
        angle = bearing(pose, pixel[0])
        if self.rows:
            t, p, a, h, y = self.rows[-1]
            if (
                not 0 < stamp - t <= 1.1
                or bool(h) != bool(height)
                or abs(math.remainder(angle - a, math.tau)) > 0.40
                or abs(pixel[1] - y) > 200
            ):
                self.rows.clear()
        self.rows.append((stamp, pose, angle, height, pixel[1]))
        self.reason = "short_track"
        if len(self.rows) < 3:
            return
        # A near-axial approach has little parallax. For a fixed tracked
        # extent, inverse pixel height varies linearly with axial depth.
        if height:
            start = self.rows[0]
            self.reason = "weak_expansion"
            if (
                len(self.rows) < 4
                or height < 1.24 * start[3]
                or any(
                    abs(math.remainder(a - angle, math.tau)) > 0.21
                    or abs(math.remainder(p.yaw - a, math.tau)) > 0.52
                    for _, p, a, _, _ in self.rows
                )
            ):
                return
            estimates = []
            for _, p, _, h, _ in list(self.rows)[:-1]:
                dx, dy = pose.x - p.x, pose.y - p.y
                advance = math.cos(angle) * dx + math.sin(angle) * dy
                if advance > 0.16 and height / h > 1.08:
                    estimates.append(advance / (height / h - 1))
            if len(estimates) < 3:
                return
            estimates.sort()
            d = estimates[len(estimates) // 2]
            if 0.15 < d < 12 and sum(abs(v - d) < 0.25 * d for v in estimates) >= max(
                3, 0.7 * len(estimates)
            ):
                self.reason = "scale"
                return d
            self.reason = "inconsistent_scale"
            return
        rays = []
        for _, p, a, _, _ in reversed(self.rows):
            if all(math.hypot(p.x - x, p.y - y) > 0.16 for x, y, _ in rays):
                rays.append((p.x, p.y, a))
        self.reason = "weak_parallax"
        if len(rays) < 3:
            return
        hit = intersect(rays)
        if not hit or hit[1] < 3:
            return
        x, y = hit[0]
        error = math.remainder(math.atan2(y - pose.y, x - pose.x) - angle, math.tau)
        if abs(error) < 0.11:
            self.reason = "opos"
            return math.hypot(x - pose.x, y - pose.y)


class Monitor:
    """Compare requested translation, actual displacement and target progress independently."""

    def __init__(self):
        self.visual = VisualRange()
        self.commands = deque(maxlen=96)
        self.rows = deque(maxlen=80)
        self.motion = deque(maxlen=80)
        self.track_source = None
        self.key = None
        self.travel = 0.0
        self.state = "uncertain"
        self.repeats = 0

    def direction(self, key, stamp, pose):
        """Recall a recent bearing for choosing a scan, never a drive target."""
        if self.key != key or not pose:
            return
        from exploration import bearing

        latest = None
        skipped = False
        for t, p, _, _, px, height, source in reversed(self.rows):
            if (
                source == "conflict"
                or not 0 <= stamp - t <= 2.5
                or p.distance(pose) > 0.75
            ):
                return
            if not px:
                if latest:
                    if skipped:
                        return
                    skipped = True
                continue
            if len(px) != 2 or not 0 < px[0] < 1000:
                return
            ray = bearing(p, px[0])
            if latest:
                stamp2, yaw2, y2, height2 = latest
                # One missing target pixel can separate consistent bearings.
                # Never join a tracked object base to an OPOS point or fill a
                # missing sample in the range, identity or arrival histories.
                if skipped and (
                    bool(height2) != bool(height)
                    or not (0 < px[1] < 1000 and 0 < y2 < 1000)
                    or abs(y2 - px[1]) > 200
                ):
                    return
                if stamp2 - t < 1.1 and abs(math.remainder(yaw2 - ray, math.tau)) < 0.2:
                    return math.degrees(math.remainder(yaw2 - pose.yaw, math.tau))
                return
            latest = t, ray, px[1], height

    def command(self, stamp, speed, expiry):
        self.commands.append((stamp, speed, expiry))

    def demand(self, stamp):
        for start, speed, end in reversed(self.commands):
            if start <= stamp:
                return speed if stamp < end else 0.0
        return 0.0

    def approach_factor(self, now, coast):
        """Scale a moving arc only. Inverse apparent height approximates range."""
        if len(self.rows) < 4 or self.state not in ("approaching", "on_track"):
            return 1.0
        suffix = list(self.rows)[-4:]
        t, p, _, _, _, h, _ = suffix[0]
        end, q, _, _, pixel, last, _ = suffix[-1]
        # Absolute box size depends on the object. Sustained expansion with
        # odometry support measures closing rate even above the image midline.
        closing_track = all(r[6] == "scale" for r in suffix) and all(
            a[3] > b[3] for a, b in zip(suffix, suffix[1:])
        )
        if (
            not 0 <= now - end <= 1
            or not pixel
            or not h
            or not last
            or any(r[6] == "conflict" for r in suffix)
            or (not closing_track and (last < 1.5 * h or pixel[1] < 600))
            or q.distance(p) < 0.18
            or abs(math.remainder(p.yaw - q.yaw, math.tau)) > 0.32
            or abs(pixel[0] - 500) > 290
            or any(
                not a[5] or not b[5] or a[5] > b[5] or b[0] - a[0] > 0.8
                for a, b in zip(suffix, suffix[1:])
            )
        ):
            return 1.0
        # Extrapolate to the next update plus measured coasting. This is
        # a pacing hint only, never a stop command or an arrival decision.
        closing = (last / h - 1) / (end - t)
        horizon = (now - end) + (end - t) / 3 + coast
        fraction = horizon * closing
        original = (
            max(0.5, min(1.0, 1.25 - 0.75 * fraction))
            if last >= 1.5 * h and pixel[1] >= 600
            else 1.0
        )
        if closing_track:
            return min(original, max(0.65, 1.0 - max(0.0, fraction - 0.18)))
        return original

    def review(self, visible):
        # Only hand off for a fresh look. Never certify a visit from geometry.
        if len(self.motion) < 4 or self.motion[-1][2] < 0.12:
            return
        if self.state == "stalled" and self.repeats >= 3:
            return self.state
        if len(self.rows) < 4 or visible or self.rows[-2][4] is not None:
            return
        if self.state in ("overshot", "edge_lost") and self.repeats >= 2:
            return self.state
        if self.state == "deviating" and self.repeats >= 3 and self.rows[-1][3] < 2.5:
            return self.state

    def observe(
        self,
        key,
        stamp,
        pose,
        requested,
        xy,
        pixel,
        *,
        height=None,
        source=None,
        track_source=None,
    ):
        if pose is None:
            return
        if self.key != key or (self.motion and stamp - self.motion[-1][0] > 1.5):
            if self.key is not None and self.key != key:
                self.commands.clear()
                self.travel = 0.0
            self.rows.clear()
            self.motion.clear()
            self.track_source = None
            self.visual = VisualRange()
            self.repeats = 0
            self.key = key
        if self.motion and stamp <= self.motion[-1][0]:
            return
        if self.motion:
            self.travel += pose.distance(self.motion[-1][1])
        # Keep odometry and command history independent of which detector
        # currently supplies the pixel. Missing pixels remain real dropouts.
        self.motion.append((stamp, pose, requested))
        while stamp - self.motion[0][0] > 3:
            self.motion.popleft()
        changed = bool(track_source and self.track_source not in (None, track_source))
        if changed:
            self.rows.clear()
            self.visual = VisualRange()
            if self.state != "stalled":
                self.repeats = 0
        if track_source:
            self.track_source = track_source
        distance = math.dist((pose.x, pose.y), xy) if xy is not None else None
        if source == "conflict":
            distance = None
            pixel = height = None
        if distance is None and source != "conflict":
            distance = self.visual.update(stamp, pose, pixel, height)
            if distance is not None:
                source = self.visual.reason
        else:
            self.visual.rows.clear()
            self.visual.reason = "conflict" if source == "conflict" else "external"
        self.rows.append((stamp, pose, requested, distance, pixel, height, source))
        while stamp - self.rows[0][0] > 3:
            self.rows.popleft()
        t, p, _ = self.motion[0]
        moved = p.distance(pose)
        rotation = max(
            abs(math.remainder(r[1].yaw - p.yaw, math.tau)) for r in self.motion
        )
        state = "uncertain"
        distances = []
        for row in reversed(self.rows):
            if row[6] != source or row[3] is None:
                break
            distances.append(row[3])
        distances.reverse()
        if rotation > 0.42 and moved < 0.18:
            state = "turning"
        elif (
            stamp - t >= 2
            and max(p.distance(r[1]) for r in self.motion) < 0.06
            and sum(r[2] > 0.12 for r in self.motion) >= 0.75 * len(self.motion)
        ):
            state = "stalled"
        elif distance is not None and len(distances) >= 4 and rotation < 0.65:
            nearest = min(distances)
            if (
                nearest < 0.75
                and distances[0] - nearest > 0.28
                and distance - nearest > 0.26
            ):
                state = "overshot"
            elif (
                distance - distances[0] > 0.45 and self.rows[0][1].distance(pose) > 0.45
            ):
                state = "deviating"
            elif distances[0] - distance > 0.12:
                state = "on_track"
        elif distance is not None and distances[0] - distance > 0.12:
            state = "on_track"
        if distance is None and rotation < 0.42 and state == "uncertain":
            # A close object can also leave below the frame. Retain only
            # the trend up to the last sighting, never the lost range.
            seen = []
            for r in reversed(self.rows):
                if r[6] == "conflict":
                    break
                if r[4] is not None:
                    seen.append(r)
                elif seen:
                    break
            seen.reverse()
            if len(seen) >= 2:
                last = seen[-1]
                if (
                    not pixel
                    and last[6] == "scale"
                    and last[4][1] > 630
                    and seen[-2][6] == "scale"
                    and last[3] < seen[-2][3]
                    and last[4][1] - seen[0][4][1] > 65
                    and last[1].distance(pose) > 0.1
                ):
                    state = "edge_lost"
                elif (
                    pixel
                    and seen[0][1].distance(pose) > 0.1
                    and pixel[1] - seen[0][4][1] > 65
                ):
                    state = "approaching"
                elif (
                    not pixel
                    and stamp - last[0] > 0.6
                    and last[1].distance(pose) > 0.25
                    and all(
                        abs(r[4][0] - 500) > 300 and r[4][1] > 630 for r in seen[-2:]
                    )
                ):
                    state = "edge_lost"
        if state == "on_track" and source == "scale":
            state = "approaching"
        if state == "uncertain" and distance is None and rotation < 0.25 and height:
            # Use only the uninterrupted strong track. An apparent size trend
            # cannot override a metric conflict or trigger a visit.
            recent = []
            for row in reversed(self.rows):
                if not row[5]:
                    break
                recent.append(row)
            if (
                len(recent) >= 4
                and recent[-1][1].distance(pose) > 0.4
                and min(height, recent[1][5]) >= recent[-1][5] * 1.35
            ):
                state = "approaching"
        self.repeats = self.repeats + 1 if self.state == state else 1
        self.state = state
        return dict(
            state=state,
            track_source=track_source,
            track_changed=changed,
            estimate_source=source or "unknown",
            range_evidence=self.visual.reason,
            requested_mps=round(requested, 3),
            displacement_m=round(moved, 3),
            travel_m=round(self.travel, 3),
            tracked_height=height,
            distance_m=round(distance, 3) if distance is not None else None,
            repeats=self.repeats,
        )


class GoalToken(NamedTuple):
    epoch: int
    run: str
    version: str
    step: int
    generation: int
    kind: str
    goal: str
    relation: str | None
    destination: int | None


def prefer(order, allowed, preference):
    """Reorder a local shortlist only. Cloud output cannot add a skill."""
    if (
        preference in allowed
        and preference in order
        and preference in ("scan_left", "scan_right")
    ):
        return [preference] + [item for item in order if item != preference]
    return order


def approach_boundary(growth, box, watch):
    """Mask drift alone means lost framing, not a near-field stop."""
    if box and (box.near or box.review_on_loss):
        return "box_flow" if box.near else "box_loss"
    if growth.edge:
        _, bottom, height, _ = growth.last
        if not (
            growth.rapid_expansion
            or (height >= 30 and bottom >= 134)
            or (watch and watch.close and not watch.review_only)
        ):
            return "reframe"
        return "visual_edge"
    return "visual_growth"


class Handoff:
    """The supervisor alone commits visits. A skill can only return evidence."""

    def __init__(self):
        self.epoch = self.sequence = 0
        self.active = self.report = None

    def bind(self, run, version, step, generation, kind, goal, relation, destination):
        identity = (run, version, step, generation, kind, goal, relation, destination)
        if not self.active or self.active[1:] != identity:
            self.epoch += 1
            self.active = GoalToken(self.epoch, *identity)
            self.report = None
            self.missed_sectors = 0
        return self.active

    def end(
        self,
        token,
        stop,
        route,
        candidates,
        state,
        distance,
        attempts,
        *,
        stamp=None,
        plan=(),
    ):
        if token is None or self.active != token:
            return
        self.sequence += 1
        self.report = dict(
            report_id=f"{token.epoch}/{self.sequence}",
            ended=stamp,
            plan=list(plan),
            epoch=token.epoch,
            goal=token.goal,
            generation=token.generation,
            destination=token.destination,
            candidate_id=(candidates.get("best") or {}).get("candidate_id"),
            status="needs_observation",
            stop=stop,
            route_hit=route,
            candidates=candidates,
            state=state,
            distance_m=round(distance, 3),
            attempts=attempts[-4:],
            verify="原目标身份与停靠位置" if token.kind == "go" else "当前技能结束条件",
        )
        return self.report

    def resolve(self, token, stamp, obs, *, conflict=False):
        """Use measured effects only. Never mark a visit or run a planned action here."""
        row = self.report
        if (
            not row
            or self.active != token
            or row["status"] != "needs_observation"
            or not math.isfinite(stamp)
            or (row["ended"] is not None and stamp <= row["ended"])
        ):
            return
        action = obs.get("action")
        visible = obs.get("target_visible") and obs.get("target_consistent")
        plan = row["plan"]
        next_skill = None
        if (
            conflict
            or obs.get("appearance_dispute")
            or obs.get("target_consistent") is False
            and obs.get("target_visible")
        ):
            status = "conflict"
        elif action == "arrived":
            status = "verification_pending"
        elif action == "navigate" and visible:
            status = "candidate_seen"
            if plan in (
                ["explore", "observe_scene", "navigate"],
                ["route_follow", "observe_scene", "navigate"],
            ):
                next_skill = "navigate"
        elif token.kind in ("return", "revisit") and action in ("align", "navigate"):
            status = "route_observed"
        elif action in ("blocked", "ambiguous", "help", "relocalize"):
            status = "needs_recovery"
        elif token.kind in ("follow", "recall"):
            status = "person_seen" if action == "person" else "searching"
        else:
            status = "searching"
        if status in ("candidate_seen", "verification_pending", "route_observed"):
            self.missed_sectors = 0
        elif (
            plan[:1] == ["explore"]
            and row["state"] == "search_detour"
            and status in ("searching", "needs_recovery")
        ):
            self.missed_sectors += 1
        resolution = dict(
            report_id=row["report_id"],
            status=status,
            stamp=stamp,
            action=action,
            next_skill=next_skill,
            missed_sectors=self.missed_sectors,
        )
        self.report = {**row, **resolution}
        return resolution

    def commit(self, token, node):
        if (
            not token
            or token != self.active
            or not self.report
            or self.report["status"] == "verified"
        ):
            return
        result = dict(
            report_id=self.report["report_id"], status="verified", instance_node=node
        )
        self.report = {**self.report, **result}
        return result

    def recovery_context(self, token, outcomes=()):
        if not token or token != self.active or token.kind != "go":
            return
        # A scan can finish after the trajectory report. Its measured result
        # belongs to one live goal, never another step or odometry generation.
        recent = [row for owner, row in outcomes if owner == token][-4:]
        report = self.report or {}
        attempts = [row["strategy"] for row in recent] or report.get("attempts", [])
        if len(attempts) < 2 and report.get("state") not in (
            "edge_lost",
            "overshot",
            "deviating",
            "stalled",
        ):
            return
        return dict(
            state=report.get("state", "searching"),
            stop=report.get("stop"),
            distance_m=report.get("distance_m"),
            candidate_id=report.get("candidate_id"),
            attempts=attempts,
            outcomes=[
                {
                    k: row.get(k)
                    for k in ("strategy", "success", "turn_deg", "moved_m", "effect")
                }
                for row in recent
            ],
        )

    def cancel(self):
        self.active = self.report = None


class ObservationCache:
    """Only the same decision, same exposure and identical context can be reused."""

    def __init__(self):
        self.key = self.value = None
        self.hit = False

    def observe(self, token, stamp, context, images, ask):
        key = token, stamp, copy.deepcopy(context), tuple(images)
        self.hit = self.key == key
        if (
            not self.hit
            and self.key
            and token == self.key[0]
            and images
            and 0 < stamp - self.key[1] <= 5
            and key[2:] == self.key[2:]
            and self.value.get("action") == "ambiguous"
        ):
            self.hit = True
        if not self.hit:
            answer = ask()
            self.key, self.value = key, copy.deepcopy(answer)
        return copy.deepcopy(self.value)


class Latest:
    """One reader, one replaceable preparation per adjacent mission step."""

    def __init__(self):
        self.lock = threading.Condition()
        self.closed = False
        self.worker = None
        self.tickets = {}
        self.results = {}
        self.jobs = {}
        self.skills = {}

    @staticmethod
    def _step(key):
        return key[3] if isinstance(key, tuple) and len(key) >= 8 else 0

    def reserve(self, key, stamp, pose):
        with self.lock:
            step = self._step(key)
            # A step keeps its channel on promotion from next to current.
            # Ticket identity also invalidates in-flight writes on replacement.
            for prior in tuple(self.tickets):
                if abs(prior - step) != 1:
                    del self.tickets[prior]
                    self.results.pop(prior, None)
                    self.jobs.pop(prior, None)
            self.tickets[step] = (key, stamp, pose)
            return self.tickets[step]

    def publish(self, ticket, value):
        with self.lock:
            step = self._step(ticket[0])
            if not self.closed and ticket is self.tickets.get(step):
                if value and value.get("plans"):
                    self._remember(ticket[0], value["plans"])
                # A symbolic proposal alone is not a spatial preparation.
                self.results[step] = (
                    None if value and value.keys() == {"plans"} else value
                )
                self.lock.notify_all()

    def _remember(self, key, plans):
        if len(key) == 10:
            name = key[:6] + key[8:]
            self.skills.pop(name, None)
            self.skills[name] = copy.deepcopy(plans)
            if len(self.skills) > 3:
                self.skills.pop(next(iter(self.skills)))

    def symbolic(self, key):
        # Only skill names are independent of map revision, anchor set and
        # vehicle pose. SkillTree checks their preconditions on the live facts.
        with self.lock:
            if self.closed or not self.skills:
                return
            if len(key) == 10:
                return copy.deepcopy(self.skills.get(key[:6] + key[8:]))

    def read(self, key, now, pose):
        with self.lock:
            step = self._step(key)
            if self.closed or step not in self.tickets:
                return "empty", None
            expected, stamp, origin = self.tickets[step]
            if key != expected:
                return "revision_or_goal", None
            if not 0 <= now - stamp <= 8:
                return "expired", None
            if (
                pose.distance(origin) >= 0.16
                or abs(math.remainder(pose.yaw - origin.yaw, math.tau)) >= 0.12
            ):
                return "moved", None
            if step not in self.results:
                return "pending", None
            if self.results[step] is None:
                return "failed", None
            return "ready", copy.deepcopy(self.results[step])

    def get(self, key, now, pose):
        return self.read(key, now, pose)[1]

    def submit(self, key, stamp, pose, path, *, refresh_after=4):
        with self.lock:
            if self.closed:
                return
            step = self._step(key)
            state, _ = self.read(key, stamp, pose)
            if (
                state in ("ready", "pending")
                and stamp - self.tickets[step][1] < refresh_after
            ):
                return False
            self.jobs[step] = self.reserve(key, stamp, pose), path
            if self.worker is None:
                self.worker = threading.Thread(
                    target=self._run, daemon=True, name="next-view"
                )
                self.worker.start()
            self.lock.notify()
            return True

    def _run(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.closed or self.jobs)
                if self.closed:
                    return
                step = min(self.jobs)
                ticket, path = self.jobs.pop(step)
            try:
                key = ticket[0]
                plans = self.symbolic(key)
                if plans is None:
                    plans = skill_proposals(key)
                    with self.lock:
                        if self.closed or ticket is not self.tickets.get(step):
                            continue
                        self._remember(key, plans)
                self.publish(ticket, prepare(path, key, ticket[2], plans=plans))
            # A speculative planner failure must leave the reader available
            # for the next request. Foreground planning remains authoritative.
            except Exception:
                self.publish(ticket, None)

    def close(self):
        with self.lock:
            self.closed = True
            self.jobs.clear()
            self.tickets.clear()
            self.results.clear()
            self.skills.clear()
            self.lock.notify_all()


def revision(db, site):
    row = db.execute(
        "SELECT revision FROM site_revisions WHERE site=?", (site,)
    ).fetchone()
    return row[0] if row else 0


def lookup(spatial, store, site, run, step, goal, pose):
    """A named visit can annotate an estimate, never overrule a disagreement."""
    from navigation import landmark_goal

    ray = spatial.hint(site, run, step, landmark_goal(goal), pose)
    saved = store.hint(site, run, goal, pose)
    if not ray or not saved:
        return ray or saved
    if ray.get("xy") and math.dist(ray["xy"], saved["xy"]) > 0.8:
        return dict(conflict="position")
    if (
        ray.get("bearing_deg") is not None
        and saved.get("bearing_deg") is not None
        and abs(math.remainder(ray["bearing_deg"] - saved["bearing_deg"], 360)) > 18
    ):
        return dict(conflict="bearing")
    if ray.get("xy"):
        return dict(ray, object_id=saved["object_id"])
    if saved.get("bearing_deg") is not None or ray.get("bearing_deg") is None:
        return saved
    return ray


def skill_proposals(key):
    from task_graph import solve

    kind, destination = key[8:] or ("go", None)
    plans = {}
    if kind in ("return", "revisit") and destination:
        plans["route_follow"] = solve({"known", "located"}, "visited")
    elif kind == "go":
        plans["explore"] = solve({"unknown"}, "visited")
        plans["navigate"] = solve({"visible"}, "visited")
    return plans


def prepare(path, key, pose, *, plans=None):
    from spatial import SpatialMap
    from site_memory import SiteStore

    site, run, _, step, _, goal, rev, refs = key[:8]
    kind = key[8] if len(key) > 8 else "go"
    if plans is None:
        plans = skill_proposals(key)
    result = dict(hint=None, point=None, plans=plans)
    with closing(
        sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1
        )
    ) as db:
        db.execute("BEGIN")
        if revision(db, site) != rev:
            return
        if kind != "go":
            return result
        spatial = SpatialMap.reader(db)
        store = SiteStore.reader(db)
        hint = lookup(spatial, store, site, run, step, goal, pose)
        if not hint:
            views = store.view_candidates(site, run, goal, pose)
            if views:
                result["views"] = views
                result["from_pose"] = (pose.x, pose.y, pose.yaw)
            return result
        point = None
        if refs and hint.get("source") == "aligned" and hint.get("observer"):
            point = spatial.next_viewpoint(site, run, pose, hint["observer"], refs)
        return dict(result, hint=hint, point=point)


class PendingRecovery(NamedTuple):
    key: object
    origin: object
    strategy: str
    stamp: float
    visible: bool | None
    executed: bool
    source: str


class ScanOutcome(NamedTuple):
    attempt: PendingRecovery
    pose: object
    visible: bool


class RecoveryHistory:
    """Score the fresh exposure after a skill, independent of tool success."""

    def __init__(self):
        self.views = deque(maxlen=64)
        self.surveyed = deque(maxlen=240)
        self.misses = deque(maxlen=20)
        self.recent_scans = deque(maxlen=8)
        self.pending = None
        self.last_scan = None

    def seen(self, key, pose):
        if pose:
            self.views.append((key, pose))

    def survey(self, key, pose, stamp):
        # Only repeated exposure from an earlier pass counts. Adjacent frames
        # on a slow traverse are a single view, not a loop.
        repeat = any(
            k == key
            and stamp - t > 4
            and pose.distance(p) < 0.45
            and abs(math.remainder(p.yaw - pose.yaw, math.tau)) < 0.38
            and any(
                r == key and t < u < stamp and pose.distance(q) > 0.9
                for r, q, u in self.surveyed
            )
            for k, p, t in self.surveyed
        )
        if self.surveyed:
            k, p, t = self.surveyed[-1]
            if (
                k == key
                and pose.distance(p) < 0.22
                and abs(math.remainder(p.yaw - pose.yaw, math.tau)) < 0.20
            ):
                return repeat
        self.surveyed.append((key, pose, stamp))
        return repeat

    def novel(self, key, pose, yaw):
        return not any(
            k == key
            and p.distance(pose) < 0.45
            and abs(math.remainder(p.yaw - yaw, math.tau)) < 0.38
            for k, p in self.views
        ) and not any(
            k == key
            and p.distance(pose) < 0.45
            and abs(math.remainder(p.yaw - yaw, math.tau)) < 0.38
            for k, p, _ in self.surveyed
        )

    def unexamined(self, key, pose, degrees):
        # Centre a peripheral cue even inside the current field of view.
        # The current exposure itself is not a prior centred inspection.
        yaw = pose.yaw + math.radians(degrees)
        return not any(
            k == key
            and p.distance(pose) < 0.45
            and abs(math.remainder(p.yaw - yaw, math.tau)) < math.radians(9)
            for k, p in self.views
        )

    def extend_scan(self, key, pose, action, origin):
        """Expand a successful but unproductive observation into an unseen sector."""
        if self.pending or not self.misses or self.misses[-1] != (key, origin, action):
            return
        if self.last_scan and (self.last_scan.visible or not self.last_scan.attempt.executed):
            return
        side = 1 if action == "scan_left" else -1
        progress = side * math.degrees(math.remainder(pose.yaw - origin.yaw, math.tau))
        if origin.distance(pose) > 0.45 or progress < 8:
            return
        # The second view must cover new ground. Never rewind the previous yaw.
        yaw = pose.yaw + side * math.radians(35)
        if self.novel(key, pose, yaw):
            return 35 * side

    def rank(self, key, pose, baseline, choices, prior=None):
        def cost(name):
            yaw = baseline + math.radians(35 if name == "scan_left" else -35)
            repeated = name.startswith("scan_") and not self.novel(key, pose, yaw)
            failures = sum(
                k == key and pose.distance(p) < 0.9 and a == name
                for k, p, a in self.misses
            )
            # Across different places only break ties. Local coverage and measured
            # map evidence outweigh the weak preference to alternate failed scans.
            recent = [a for k, a in self.recent_scans if k == key][-3:]
            bias = 0.25 * recent.count(name)
            return 3 * failures + 2 * repeated + bias - (prior or {}).get(name, 0.0)

        scans = iter(sorted((s for s in choices if s.startswith("scan_")), key=cost))
        return [next(scans) if s.startswith("scan_") else s for s in choices]

    def begin(self, key, pose, action, stamp, visible, executed=True, *, source="replan"):
        self.last_scan = None
        self.pending = PendingRecovery(key, pose, action, stamp, visible, executed, source)

    def failed_at(self):
        if self.pending and not self.pending.executed:
            return self.pending.stamp

    def after(self, key, pose, stamp, visible):
        if not self.pending or not pose:
            return
        pending = self.pending
        old, origin, action, t, was_visible, executed, source = pending
        if old != key:
            self.pending = None
            return
        if stamp <= t:
            return
        self.pending = None
        novel = self.novel(key, pose, pose.yaw)
        self.seen(key, pose)
        if action.startswith("scan_") and source == "replan":
            self.last_scan = ScanOutcome(pending, pose, visible)
        effect = (
            "failed"
            if not executed
            else "reacquired"
            if visible and was_visible is False
            else "new_view"
            if novel
            else "unchanged"
        )
        if effect in ("unchanged", "failed") or (effect == "new_view" and not visible):
            self.misses.append((key, origin, action))
            if action.startswith("scan_"):
                self.recent_scans.append((key, action))
        elif visible:
            self.recent_scans.clear()
        return dict(
            strategy=action,
            source=source,
            visible_before=was_visible,
            effect=effect,
            productive=effect == "reacquired",
            elapsed_s=round(stamp - t, 3),
            displacement_m=round(pose.distance(origin), 3),
            new_view=novel,
            stamp=stamp,
            origin=vars(origin),
            view=vars(pose),
            visible=bool(visible),
        )


def summary(events):
    counts = dict(
        checks=0,
        missing_distance=0,
        coverage_active=0,
        overlaps=0,
        reviews=0,
        uncertain=0,
        scan_prior=0,
        skill_probes=0,
        skill_ready=0,
        paths=0,
        crossings=0,
        reacquired=0,
        views=0,
        unchanged=0,
        failed=0,
        prefetch=0,
        reused=0,
        ranked=0,
        reports=0,
        resolved=0,
        resumed=0,
        commits=0,
        reflections=0,
        fork_changes=0,
        loaded=0,
        prepared=0,
        prepared_requests=0,
        local_range=0,
        cloud_range=0,
        continuity=0,
        pivots=0,
        scan_extensions=0,
        detail_plans=0,
        detail_recovered=0,
        route_priors=0,
        high_calls=0,
        high_ms=0,
        high_tokens=0,
        high_usage=0,
        low_ms=0,
        low_calls=0,
        thinking_tokens=0,
        reported_usage=0,
        map_rejected=0,
        conflicts=0,
        detours=0,
    )
    episodes = {}
    detail_matches = set()
    for e in events:
        k = e["kind"]
        if k == "progress_check":
            counts["checks"] += 1
            counts["missing_distance"] += int(e.get("distance_m") is None)
            counts["coverage_active"] += int(e.get("search_gate") == "active")
            counts["overlaps"] += int(bool(e.get("overlap")))
            counts["uncertain"] += int(e.get("state") == "uncertain")
        elif k == "progress_review":
            counts["reviews"] += 1
        elif k == "skill_proposal":
            counts["skill_probes"] += 1
            counts["skill_ready"] += int(bool(e.get("available")))
        elif k == "scan_prior" or k == "look_plan" and e.get("source") == "survey_view":
            counts["scan_prior"] += 1
        if k == "cloud" and e.get("effort") == "high":
            counts["high_ms"] += e.get("ms") or 0
            counts["high_calls"] += 1
            tokens = (e.get("usage") or {}).get("reasoning_tokens")
            if type(tokens) is int:
                counts["high_tokens"] += tokens
                counts["high_usage"] += 1
        if k == "cloud" and e.get("effort") == "low":
            counts["low_ms"] += e.get("ms") or 0
            counts["low_calls"] += 1
            tokens = (e.get("usage") or {}).get("reasoning_tokens")
            if type(tokens) is int:
                counts["thinking_tokens"] += tokens
                counts["reported_usage"] += 1
        if k == "execution_resolution":
            counts["resolved"] += 1
        elif k == "plan_resumed":
            counts["resumed"] += 1
        elif k == "execution_commit":
            counts["commits"] += 1
        elif k == "experience_loaded":
            counts["reflections"] += 1
        elif k == "backtrack" and e.get("reason") == "unproductive_search":
            counts["fork_changes"] += 1
        if k == "decision_prepared":
            counts["prepared"] += 1
        if k == "preparation_requested":
            counts["prepared_requests"] += 1
        if k == "endpoint_continuity":
            counts["continuity"] += 1
        if k == "departure_pivot":
            counts["pivots"] += 1
        if k == "scan_extended":
            counts["scan_extensions"] += 1
        if k == "endpoint_policy":
            counts[
                "cloud_range" if e.get("source") == "semantic" else "local_range"
            ] += 1
        if k == "endpoint_recovery" and e.get("result") == "planned":
            counts["detail_plans"] += 1
        if k == "route_prior":
            counts["route_priors"] += 1
        if k == "grid_candidate":
            counts["map_rejected"] += len(e.get("excluded") or {})
        if k == "dense_comparison" and e.get("reason") == "detour":
            counts["detours"] += 1
        epoch = e.get("goal_epoch", e.get("epoch"))
        if epoch is not None or k in (
            "step",
            "verified",
            "execution_report",
            "goal_interrupted",
            "orientation_verified",
        ):
            key = e.get("step", 0), epoch
            if k == "endpoint_recovery" and e.get("result") == "aligned":
                detail_matches.add(key)
            if k == "verified" and key in detail_matches:
                counts["detail_recovered"] += 1
                detail_matches.discard(key)
            row = episodes.setdefault(
                key,
                dict(
                    step=key[0],
                    epoch=epoch,
                    goal="",
                    result="pending",
                    state="uncertain",
                    reports=0,
                    stops=0,
                    replans=0,
                    conflicts=0,
                    node=None,
                ),
            )
            if k in ("subgoal", "step", "verified", "execution_report"):
                row["goal"] = e.get("goal") or row["goal"]
            if k == "execution_report":
                row["reports"] += 1
                row["stops"] += int(bool(e.get("stop")))
                row["state"] = e.get("state", "uncertain")
            if k in ("replan_result", "front_replan") or (k == "route_recovery" and e.get("pivot")):
                row["replans"] += 1
            if k in ("instance_conflict", "landmark_conflict", "reference_rejected"):
                row["conflicts"] += 1
                counts["conflicts"] += 1
            if k in ("verified", "orientation_verified"):
                row.update(result="verified", node=e.get("node"))
            if k == "goal_interrupted":
                row["result"] = "interrupted"
        if k == "dense_path" and e.get("new_cells"):
            counts["paths"] += 1
        elif k == "dense_traversal":
            counts["crossings"] += e["new_cells"]
        elif k == "dense_layer" and e["reason"] == "loaded":
            counts["loaded"] += 1
        elif k == "recovery_evidence":
            counts["views" if e["effect"] == "new_view" else e["effect"]] += 1
        elif k == "recovery_rank" and e.get("source_runs"):
            counts["ranked"] += 1
        elif k == "background_hit":
            counts["prefetch"] += 1
        elif k == "observation_reused":
            counts["reused"] += 1
        elif k == "execution_report":
            counts["reports"] += 1
    return dict(counts, episodes=list(episodes.values()))
