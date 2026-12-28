"""Translate a revoked command into a measured, task-owned replanning boundary.

No velocity or retry of an old skill here. The live clock keeps monitoring the
link, STOP and odometry while the tool waits. A fresh Open-RUA observation is
required even when the depth signal has returned to open.
"""

from dataclasses import dataclass, replace
import math

import harness
import route_recovery
from near_field import MAX_AGE
from planner import archive_thumb
from run_contracts import MissionDeferred
from trail import Pose, paired_pose


@dataclass(frozen=True)
class Incident:
    trip: object
    sensor: object
    motor: object
    owner: str
    skill: str
    open_sequence: int = 0


def _guard(r, incident):
    """Called with the tab lock. Do not use Run.check while the output latch is set."""
    c, trip = r.c, incident.trip
    c.check(r.v)
    if c.worker is not r or c.owner != incident.owner:
        raise InterruptedError()
    now = r.clock.monotonic()
    fb = c.feedback
    if (
        not r.drive
        or not c.driving
        or not c.authorized
        or not c.owner
        or not c.run_ready
        or c.trial_only
        or c.fault
        or c.motor is not incident.motor
        or not c.motor
        or not c.motor.ready
        or not 0 <= now - c.last_beat <= 0.3
        or now >= r.deadline
        or r.j is None
        or r.j.done
        or r.j.index != trip.step
        or fb.track.generation != trip.generation
        or fb.trip != trip.generation
        or c.camera.proximity is not incident.sensor
        or not incident.sensor
    ):
        raise MissionDeferred("监护、任务或传感器状态已改变")
    c.motor.check()
    fb.guard(now)
    return now


def _archive(run, trip):
    # The brake has already gone out. Never encode on the motor path.
    jpeg, run.front_jpeg = run.front_jpeg, None
    thumb = None
    if jpeg:
        try:
            thumb = archive_thumb(jpeg)
        except (OSError, ValueError):
            pass
    with run.c.lock:
        run.c.check(run.v)
        run.journal.image(trip.stamp, thumb)
        run.record("front_frame", stamp=trip.stamp, available=thumb is not None)


def _clearance(r, incident):
    c, trip = r.c, incident.trip
    settled = None
    samples = []
    while True:
        with c.lock:
            now = _guard(r, incident)
            if r.front_trip is not trip or not r.front_hold:
                raise MissionDeferred("制动事件已变化")
            with incident.sensor.condition:
                now = r.clock.monotonic()
                reading = incident.sensor.read(now)
            if reading.level not in ("stop", "open", "slow"):
                raise MissionDeferred("前视近场数据不可用 · " + reading.level)
            fb = c.feedback
            if (
                fb.expected_stop is not None
                or not fb.track.ready(now)
                or c.motor.moving
            ):
                if settled is not None or now - trip.at > 3:
                    raise MissionDeferred("底盘未保持静止")
            else:
                if settled is None:
                    settled = now
                    r.mark("底盘已停稳 · 重新测量前视近场和当前航向")
                if now - settled > 2.0 or now - trip.at > 5.0:
                    raise MissionDeferred("近场持续受阻或未取得连续清晰画面")
                with incident.sensor.condition:
                    # Each exposure must be fresh when observed. At 10 Hz
                    # requiring all three in one TTL window loses valid sequences.
                    current = incident.sensor.clear_samples(
                        settled, r.clock.monotonic(), 1, since=trip.stamp
                    )
                if not current:
                    samples.clear()
                elif not samples or current[0].sequence != samples[-1].sequence:
                    if samples and current[0].sequence != samples[-1].sequence + 1:
                        samples.clear()
                    samples.append(current[0])
                if (
                    len(samples) >= 3
                    and paired_pose(fb.track, samples[-1].stamp) is not None
                ):
                    r.record(
                        "front_clear",
                        stamp=trip.stamp,
                        settled=settled,
                        samples=[s.stamp for s in samples],
                        skill=incident.skill,
                    )
                    r.front_hold = ""
                    r.front_trip = None
                    return samples[-1].sequence
        r.clock.sleep(0.025)


def settle(r, error, skill):
    trip = error.trip
    with r.c.lock:
        r.c.check(r.v)
        if not trip or trip is not r.front_trip or r.c.worker is not r:
            raise error
        incident = Incident(trip, r.c.camera.proximity, r.c.motor, r.c.owner, skill)
    _archive(r, trip)
    try:
        if (
            trip.level != "stop"
            or not r.j
            or r.j.done
            or r.short_forward()
            or r.j.current["kind"] not in ("go", "return", "revisit", "turn", "face")
        ):
            raise error
        r.mark("近场制动 · 保留当前目标，等待底盘停稳")
        return replace(incident, open_sequence=_clearance(r, incident))
    except MissionDeferred as exc:
        r.record("front_deferred", reason=str(exc), stamp=trip.stamp, skill=skill)
        raise


@dataclass
class History:
    """Count repeated interruptions at the same pose, not progress along a leg."""

    key: tuple | None = None
    origin: Pose | None = None
    incidents: int = 0
    change_at: tuple[int, int, Pose] | None = None

    def observe(self, trip, pose, pivot):
        key = trip.step, trip.generation
        if (
            key != self.key
            or self.origin.distance(pose) >= 0.4
            or (
                pivot
                and abs(math.remainder(self.origin.yaw - pose.yaw, math.tau))
                >= math.radians(15)
            )
        ):
            self.key, self.origin, self.incidents = key, pose, 0
        self.incidents += 1
        return self.incidents


def _wait_for_depth(r, incident, stamp):
    """RGB can arrive a frame before its depth. Do not reuse old depth or
    require the already-accepted first exposure to stay fresh a second time.
    """
    while True:
        with r.c.lock:
            _guard(r, incident)
            with incident.sensor.condition:
                now = r.clock.monotonic()
                latest = incident.sensor.open_through(incident.open_sequence, now)
            if latest is None or not 0 <= now - stamp < MAX_AGE:
                raise MissionDeferred("重定位时近场状态改变或深度未及时更新")
            if latest >= stamp:
                return
        r.clock.sleep(0.015)


def replan(r, event, history):
    """Called only after the old dispatch and its behaviour have both unwound."""
    incident = event.incident
    trip = incident.trip
    stamp, _ = event.snapshot
    r.close_continuation()
    c = r.c
    _wait_for_depth(r, incident, stamp)
    with c.lock:
        _guard(r, incident)
        track = c.feedback.track
        pose = paired_pose(track, stamp)
        with incident.sensor.condition:
            now = r.clock.monotonic()
            clear = incident.sensor.open_through(incident.open_sequence, now)
        if (
            not pose
            or stamp <= trip.at
            or not 0 <= now - stamp < MAX_AGE
            or clear is None
            or clear < stamp
            or not track.ready(now)
            or c.feedback.expected_stop is not None
            or c.motor.moving
        ):
            raise MissionDeferred("新观测与停车反馈不一致")
        pivot = not any(trip.twist[:2])
        j, guide = r.j, r.trail.active
        kind = j.current["kind"]
        # Rotation advances an explicit turn. For an approach, a succession
        # of different headings at the same point can still be a dead end.
        approach = (
            kind == "go" and not guide and not r.parked_goal()
            and not j.current.get("native_instruction")
        )
        repeats = history.observe(trip, pose, pivot and not approach)
        history.change_at = (
            (j.index, track.generation, pose) if approach and repeats >= 2 else None
        )
        # Discard all control/observation products of the interrupted dispatch.
        # Preserve the bound instance, route geometry and existing goal evidence.
        r.plan = r.last_twist = r.telemetry.pred = r.telemetry.guidance = None
        r.progress = r.watch_guide = r.reference = r.hint = r.hint_pose = None
        r.observation_pose = r.observation_rgb = r.visual_hint = None
        r.observation_cache = harness.ObservationCache()
        r.pending_approach = r.flank_origin = r.last_recovery = None
        r.executive.pending_aim = j.confirmed = None
        r.watch_visual = r.route_hit = r.rotated = False
        if kind != "turn":
            r.turn = None
        if j.current.get("native_instruction") and r.sent:
            j.current["dispatched"] = True
        if repeats > 2 and not history.change_at:
            raise MissionDeferred("原地重复触发近场制动，当前路线未取得进展")
        residual = None
        if pivot and guide and r.trail.generation == track.generation:
            residual = guide.hint(pose)["turn_deg"]
        if history.change_at:
            action, label = "change_approach", "连续制动且未离开原位，重新选择接近方式"
        elif pivot and kind in ("turn", "face"):
            action, label = "reorient", "按实测转角重算剩余动作"
        elif pivot and residual is not None:
            action, label = "realign", "按当前航向重新对准路标"
        else:
            action, label = "observe", "从停车位置重新定位目标"
        r.executive.state = "恢复"
        r.executive.replan = dict(
            reason="前视制动", action=label, result="已取得新观测"
        )
        r.record(
            "front_replan",
            action=action,
            skill=incident.skill,
            stamp=stamp,
            trigger=trip.stamp,
            pose=vars(pose),
            residual_deg=residual,
            repeats=repeats,
        )
        r.mark(label + (f" · 剩余 {residual:+g}°" if action == "realign" else ""))
    if not pivot and guide and kind in ("return", "revisit"):
        return route_recovery.recover(r, stamp, pivot=False)
