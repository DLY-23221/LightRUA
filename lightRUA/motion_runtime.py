"""Control clock, front sensor and dispatch to the motor under the console lock.

No model calls, route searches, retries of failed commands or mission transitions.
Only emit and brake write to the device. Plan updates cannot extend a command lease.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass

import harness
import near_field
from feedback_path import TrackingPath
from motor_bridge import COMMAND_TIMEOUT_S
from navigation import departure_overlap, departure_twist
from run_contracts import FrontInterrupted, MissionDeferred, StalePrediction
from trail import Pose, ViewpointGuide

ZERO = [0, 0, 0]
MAX_FRAME_AGE_S = 0.65


@dataclass(frozen=True)
class FrontTrip:
    """First rejected twist and the observation that revoked this attempt."""

    at: float
    level: str
    generation: int | None
    step: int | None
    twist: tuple[float, ...]
    stamp: float
    sequence: int = 0


def _owns_motion(run):
    return run.c.worker is run and run.c.valid(run.v)


def arm_plan(run, course, pred, stamp, row, veto, issued, paired_pose):
    # Route geometry can outlive a raw prediction only while tracked against
    # fresh sensors and within the original, non-renewable watchdog horizon.
    run.plan = {
        "course": course,
        "origin": paired_pose(run.c.feedback.track, stamp),
        "pred": pred,
        "stamp": stamp,
        "row": row["t"],
        "expiry": issued + COMMAND_TIMEOUT_S,
        "veto": veto,
    }
    run.plan["tracking"] = TrackingPath.capture(run, run.plan)


def yield_flank(run, speed, pred):
    if (
        not run.watch_visual
        or run.watch_guide
        or not run.j
        or run.j.current["kind"] != "go"
        or run.j.current.get("native_instruction")
        or run.short_forward()
        or run.trail.active
        or run.executive.landmark.identity
    ):
        return False
    reading = run.front_reading(run.clock.monotonic())
    angle = near_field.flank_view(reading, speed, pred)
    if not angle:
        return False
    track = run.c.feedback.track
    if not track.rows:
        return False
    pose = Pose.from_row(track.rows[-1])
    run.brake()
    if run.flank_origin:
        step, epoch, origin, *_ = run.flank_origin
        if (step, epoch) == (run.j.index, track.generation) and origin.distance(
            pose
        ) < 0.55:
            run.record("flank_repeat", side=reading.side, stamp=reading.stamp)
            raise MissionDeferred("同一位置反复朝向近侧障碍，已撤销运动")
    run.flank_origin = (
        run.j.index,
        track.generation,
        pose,
        angle,
        reading.stamp,
        speed,
        pred,
    )
    run.record(
        "flank_review", side=reading.side, stamp=reading.stamp, rejected=list(speed)
    )
    return True


def inspect_flank(run, paired_pose):
    # Revalidate on a later exposure at standstill. A prior can change
    # where to look but it cannot authorize driving through an obstacle.
    with run.c.lock:
        run.check()
        step, epoch, origin, angle, stamp, speed, pred = run.flank_origin
        track = run.c.feedback.track
        now = run.clock.monotonic()
        reading = run.front_reading(now)
        if (
            not reading
            or reading.stamp <= stamp
            or not track.rows
            or (step, epoch) != (run.j.index, track.generation)
            or not track.view(now)["still"]
            or near_field.flank_view(reading, speed, pred) != angle
        ):
            return
        pose = Pose.from_row(track.rows[-1])
        if (
            origin.distance(pose) > 0.25
            or abs(math.remainder(origin.yaw - pose.yaw, math.tau)) > 0.15
        ):
            return
        sectors = (
            run.c.scan.sectors(run.site, run.trail.id, pose) if run.c.scan else None
        )
        if sectors and sectors[1 if angle > 0 else 2] != "floor":
            return
        captured, image = run.frame()
        current = paired_pose(track, captured)
        if (
            captured < reading.stamp
            or current is None
            or current.distance(pose) > 0.10
            or abs(math.remainder(current.yaw - pose.yaw, math.tau)) > 0.09
        ):
            return
        run.reference, run.hint_pose = image, current
        run.j.confirmed = None
        run.record("flank_scan", degrees=angle, stamp=reading.stamp)
        run.mark("预测轨迹朝向近侧障碍，调整观察方向")
    run.tools.call("turn_relative", angle)


def front_reading(run, now):
    monitor = getattr(run.c.camera, "proximity", None)
    if monitor is not None:
        with _publication_gate(monitor):
            return monitor.read(max(now, run.clock.monotonic()))
    if getattr(run.c.motor, "requires_front", False) is True:
        return near_field.Reading("unavailable", timing=near_field.timing_snapshot(now))


def _publication_gate(monitor):
    return (
        monitor.condition if isinstance(monitor, near_field.Monitor) else nullcontext()
    )


def stop_front(run, reading, speed):
    if not _owns_motion(run) or run.front_hold:
        return
    trip = run.front_trip = FrontTrip(
        run.clock.monotonic(),
        reading.level,
        run.c.feedback.track.generation,
        run.j.index if run.j else None,
        tuple(speed),
        reading.stamp,
        reading.sequence,
    )
    run.front_hold = (
        "前视近场受阻，已撤销运动"
        if reading.level == "stop"
        else "前视近场数据不可用 · " + reading.level
    )
    run.brake()
    run.telemetry.pred = None
    run.front_jpeg = None
    if (
        reading.level == "stop"
        and run.drive
        and run.c.driving
        and run.c.authorized
        and run.j
        and not run.j.done
        and run.j.current["kind"] in ("go", "return", "revisit", "face", "turn")
    ):
        run.front_jpeg = near_field.stop_jpeg(run.c.camera, reading.stamp)
    run.record(
        "front_brake",
        triggered_at=trip.at,
        generation=trip.generation,
        step=trip.step,
        sequence=trip.sequence,
        level=reading.level,
        side=reading.side,
        stamp=reading.stamp,
        timing=reading.timing,
        profile=reading.profile,
        rejected=list(speed),
    )
    run.mark(run.front_hold)


def _interrupt_front(run, reading, speed):
    run.stop_front(reading, speed)
    raise FrontInterrupted(run.front_hold, run.front_trip)


def _front_guard(run, now, speed):
    reading = run.front_reading(now)
    if reading and reading.level not in ("open", "slow"):
        _interrupt_front(run, reading, speed)
    return reading


def _revoke_flank(run, reading, twist):
    """Only current near-side measurements can veto a departing bend."""
    if not (
        near_field.into_near_flank(reading, twist)
        and (run.watch_visual or isinstance(run.watch_guide, ViewpointGuide))
        and run.executive.exit_landmark
    ):
        return False
    run.exit_conflict = True
    run.exit_side = reading.side
    run.brake()
    run.telemetry.pred = None
    run.record(
        "departure_flank", side=reading.side, stamp=reading.stamp,
        profile=reading.profile, rejected=list(twist),
    )
    run.mark("离站轨迹朝向近侧障碍，重新选择观察方向")
    return True


def control_tick(run, now):
    """Called by the console clock, under the same lock as STOP."""
    c = run.c
    if not _owns_motion(run):
        run.plan = None
        return
    if run.front_hold:
        return
    # The tick began before link checks, feedback processing and route checks.
    # The independent depth worker can already be on a newer exposure.
    now = max(now, run.clock.monotonic())
    if run.last_twist and c.motor and c.motor.moving:
        try:
            reading = _front_guard(run, now, run.last_twist)
            if now < run.motion_until and _revoke_flank(run, reading, run.last_twist):
                return
        except FrontInterrupted:
            return
    rows = c.feedback.track.rows
    if (
        run.progress
        and rows
        and not run.rotated
        and run.progress.loop(Pose.from_row(rows[-1]))
    ):
        run.rotated = True
        run.brake()
        run.mark("转向后平移进展不足，停车重新定位")
    p = run.plan
    if not p:
        return
    if (
        not c.authorized
        or not c.motor
        or now >= p["expiry"]
        or now - c.last_beat > 0.3
        or c.feedback.expected_stop is not None
    ):
        run.plan = None
        return
    if p["veto"] is not None and p["veto"].is_set():
        run.brake()
        return
    if not rows or rows[-1]["t"] <= p["row"]:
        return
    row = rows[-1]
    tracking = p.get("tracking")
    deadline = p["expiry"]
    if tracking and not tracking.current(run, now):
        run.plan = None
        return
    local = now - p["stamp"] >= MAX_FRAME_AGE_S
    if local:
        if not tracking:
            run.plan = None
            return
        if not tracking.live(run, now):
            # No second exposure yet. Keep waiting only within the first
            # command's lease. A broken sequence can never qualify again.
            if tracking.sensor.latest.sequence != tracking.sequence:
                run.plan = None
            return
        deadline = tracking.horizon
    p["row"] = row["t"]
    speed = p["course"].command(p["pred"], row, run.watch_guide)
    if speed is None:
        run.brake()
        run.route_hit = True
        return
    speed = run.departure_command(speed)
    if speed is None:
        return
    try:
        run.emit(
            speed, p["stamp"], deadline=deadline, path=p["pred"].get("waypoints"),
            tracking=tracking if local else None,
        )
    except FrontInterrupted:
        return
    except StalePrediction:
        run.plan = None


def departure_command(run, speed):
    """One policy for model outputs and feedback updates, under the control lock."""
    if run.exit_conflict:
        return None
    if run.watch_visual and speed[0] > 0 and run.j and run.j.current["kind"] == "go":
        generation = run.c.feedback.track.generation
        if run.monitor.key == (run.j.index, generation, run.j.current["goal"]):
            delays = sorted(d for gen, d in run.stop_delays if gen == generation)
            coast = delays[len(delays) // 2] if delays else 0
            factor = run.monitor.approach_factor(run.clock.monotonic(), coast)
            if factor < 1:
                run.record(
                    "approach_pace",
                    factor=round(factor, 3),
                    coast_s=coast,
                    stamp=run.monitor.rows[-1][0],
                    source=run.monitor.rows[-1][6],
                )
                speed = [v * factor for v in speed]
    ex = run.executive
    if (
        not (run.watch_visual or isinstance(run.watch_guide, ViewpointGuide))
        or not ex.exit_landmark
        or not any(speed[:2])
    ):
        return speed
    track = run.c.feedback.track
    pose = Pose.from_row(track.rows[-1]) if track.rows else None
    old = ex.exit_bearing(pose, track.generation)
    if old is None:
        return speed
    twist = departure_twist(speed)
    if twist is not speed:
        run.record("departure_pivot", raw=list(speed), command=twist)
    reading = run.front_reading(run.clock.monotonic())
    # The previous station is a reference for reporting, never an occupied
    # sector. Revoke a bend only on independent live flank evidence. STOP and
    # sensor loss always flow through the shared final dispatch interlock.
    if _revoke_flank(run, reading, twist):
        return None
    if (
        not run.shared_heading
        and reading and reading.level in ("open", "slow")
        and departure_overlap(old, twist, COMMAND_TIMEOUT_S)
    ):
        run.shared_heading = True
        run.record(
            "departure_shared", bearing_deg=round(math.degrees(old), 1),
            stamp=reading.stamp, level=reading.level, proposed=list(twist),
        )
    return twist


def _map_sectors(run, speed):
    if (
        run.watch_visual
        and speed[0] > 0
        and run.c.scan
        and run.c.feedback.track.rows
        and run.trail.generation == run.c.feedback.track.generation
    ):
        pose = Pose.from_row(run.c.feedback.track.rows[-1])
        sectors = run.c.scan.sectors(run.site, run.trail.id, pose)
        if sectors != run.front_sectors:
            run.record("dense_motion", sectors=sectors, pose=vars(pose))
            run.front_sectors = sectors
        return sectors


def _cautious_twist(run, reading, speed, path, sectors):
    allow_bend = (
        run.watch_visual
        and not run.watch_guide
        and run.j
        and run.j.current["kind"] == "go"
        and not run.short_forward()
        and not run.j.current.get("native_instruction")
    )
    if sectors:
        # The map can veto an adjustment, never initiate it or clear live risk.
        lane = sectors[1] if reading.side == "right" else sectors[2]
        allow_bend = allow_bend and lane == "floor"
    return near_field.caution(speed, reading, path if allow_bend else None)


def front_limits(run, reading, speed, end, path, sectors=None):
    """Apply live sensor constraints to a requested twist. Never creates a command."""
    if reading:
        if reading.level not in ("open", "slow"):
            _interrupt_front(run, reading, speed)
        if reading.level != run.front_level:
            run.record(
                "front_risk",
                level=reading.level,
                side=reading.side,
                stamp=reading.stamp,
                profile=reading.profile,
            )
        run.front_level = reading.level
        if reading.level == "slow":
            raw = speed
            speed = _cautious_twist(run, reading, raw, path, sectors)
            if abs(speed[1] - 0.45 * raw[1]) > 1e-6:
                run.record(
                    "front_bend",
                    side=reading.side,
                    raw=raw,
                    command=speed,
                    stamp=reading.stamp,
                )
        elif sectors and sectors[0] == "blocked":
            speed = [v * 0.45 for v in speed]
        limit = reading.stamp + near_field.MAX_AGE
        end = min(end, limit) if end is not None else limit
    return speed, end


@dataclass(frozen=True)
class _Dispatch:
    owner: str | None
    motor: object
    monitor: object
    generation: int
    stamp: float
    end: float | None
    tracking: TrackingPath | None = None

    def check(self, run):
        c = run.c
        run.check()
        if c.worker is not run or c.owner != self.owner or c.motor is not self.motor:
            raise InterruptedError()
        if c.feedback.track.generation != self.generation:
            raise RuntimeError("里程参考系变化，未发送动作")
        if getattr(c.camera, "proximity", None) is not self.monitor:
            raise RuntimeError("相机已切换，未发送动作")
        now = run.clock.monotonic()
        if (
            not self.owner
            or not run.drive
            or not c.driving
            or not c.authorized
            or not 0 <= now - c.last_beat <= 0.3
        ):
            raise RuntimeError("监护失联")
        if self.tracking:
            if (
                self.stamp != self.tracking.frame
                or self.end != self.tracking.horizon
                or not self.tracking.current(run, now)
            ):
                raise StalePrediction("轨迹跟踪观测已变化，等待新预测")
        elif not 0 <= now - self.stamp < MAX_FRAME_AGE_S:
            raise StalePrediction("画面过期，未发送动作")
        if self.end is not None and not now < self.end:
            raise StalePrediction("轨迹已过期，未发送动作")
        return now


def _send_motion(run, dispatch, speed, path):
    now = dispatch.check(run)
    reading = _front_guard(run, now, speed)
    sectors = _map_sectors(run, speed) if reading else None
    now = dispatch.check(run)
    reading = run.front_reading(now)
    raw = speed
    if _revoke_flank(run, reading, raw):
        raise StalePrediction("离站时近场观测已改变")
    speed, end = front_limits(run, reading, raw, dispatch.end, path, sectors)
    fb = run.c.feedback
    if fb.trip is not None and fb.command_since is None and not fb.track.ready(now):
        fb.guard(now)
        raise StalePrediction("起步前反馈尚未稳定，等待新预测")
    fb.sending(now, speed)

    # Feedback can drain a backlog. Use a fresh time and observation at commit.
    # Serialize just this last sample and the pipe write with depth publication.
    try:
        with _publication_gate(dispatch.monitor):
            now = dispatch.check(run)
            final = run.front_reading(now)
            if final is None or final.level in ("open", "slow"):
                if dispatch.tracking and not dispatch.tracking.live(run, now):
                    raise StalePrediction("近场观测不再连续，结束本次轨迹跟踪")
                if (
                    final
                    and final.level == "slow"
                    and final != reading
                    and _cautious_twist(run, final, raw, path, sectors) != speed
                ):
                    raise StalePrediction("近场约束变化，等待新预测")
                if end is not None and now >= end:
                    raise StalePrediction("运动授权过期，未发送动作")
                dispatch.motor.send(speed, end)
                return speed, end, reading
    except RuntimeError:
        # sending() has already entered the feedback command window.
        run.brake()
        raise
    # Camera.put takes camera.lock before the publication gate. Release it
    # before obtaining the exact exposure from the camera ring.
    _interrupt_front(run, final, speed)


def emit(run, speed, stamp, deadline, path, checked_velocity, tracking=None):
    with run.c.lock:
        end = deadline if deadline is not None else run.trial_deadline
        dispatch = _Dispatch(
            run.c.owner,
            run.c.motor,
            getattr(run.c.camera, "proximity", None),
            run.c.feedback.track.generation,
            stamp,
            end,
            tracking,
        )
        speed = checked_velocity(speed)
        if any(speed) and run.parked_goal():
            run.brake()
            raise RuntimeError("原目标近处核验中，不下发运动")
        reading = None
        if any(speed):
            speed, end, reading = _send_motion(run, dispatch, speed, path)
            if any(speed):
                run.motion_serial += 1
        else:
            dispatch.check(run)
            run.c.feedback.stopped_command()
            dispatch.motor.send(speed, end)
        run.last_twist = speed if any(speed) else None
        if speed[0] or speed[1]:
            run.executive.translation_requested = True
        issued = run.clock.monotonic()
        expiry = issued + COMMAND_TIMEOUT_S
        previous_until = run.motion_until
        run.motion_until = min(expiry, end) if end is not None else expiry
        run.last_motion_sample = reading
        if hasattr(run, "monitor"):
            run.monitor.command(
                issued,
                math.hypot(*speed[:2]),
                run.motion_until,
            )
        trial = run.c.feedback.track.record
        run.record(
            "request",
            path_id=getattr(run, "tracking_path", None) if run.watch_guide else None,
            speed=list(speed),
            frame=stamp,
            front=reading.level if reading else None,
            front_stamp=reading.stamp if reading else None,
            controller=deadline is not None,
            local_tracking=tracking is not None,
            valid_until=run.motion_until,
            gap_ms=round(max(0, issued-previous_until)*1000) if previous_until else None,
            trial=trial.get("id") if trial else None,
        )
        run.sent = run.sent or any(speed)
        return speed


def confirm_stop(run, requested, now):
    track = run.c.feedback.track
    data = harness.stop_feedback(track.rows, requested) or {}
    run.record(
        "still_feedback",
        requested=requested,
        confirmed_ms=round(1000 * (now - requested)),
        **data,
    )
    if data.get("equivalent_s") is not None:
        run.stop_delays.append((track.generation, data["equivalent_s"]))


def brake(run):
    with run.c.lock:
        run.plan = run.last_twist = None
        run.last_motion_sample = None
        run.motion_until = 0.0
        if _owns_motion(run) and run.c.motor:
            was_moving = run.c.motor.moving
            run.c.motor.send(ZERO)
            if hasattr(run, "monitor"):
                run.monitor.command(run.clock.monotonic(), 0.0, 0.0)
            if was_moving:
                run.record("brake", speed=list(ZERO))
            run.c.feedback.stopped_command()


def await_stop(run):
    # A fast cloud response must not race the independent feedback window.
    while run.drive:
        with run.c.lock:
            run.check()
            if run.c.feedback.expected_stop is None:
                return
        run.clock.sleep(0.04)


def discard_late(run, age, pred, tracker):
    # Keep the operator's current run, never extend or replay the previous velocity.
    run.brake()
    tracker.good = 0
    with run.c.lock:
        run.check()
        run.telemetry.pred = None
        run.telemetry.skipped += 1
        run.mark(
            f"已跳过迟到预测 · 帧龄 {round(age * 1000)} ms · 推理 {pred.get('ms', '—')} ms · 自动取新帧"
        )
    run.await_stop()
    run.check()
