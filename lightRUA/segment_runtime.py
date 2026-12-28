"""One LightNav episode. All command authority remains in Run.emit.

The lifecycle follows the controller / progress / goal separation in Nav2
ControllerServer.computeControl. Each frame has one exposure-time pose for
geometry and a separate latest odometry row for control.
"""

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum, auto
import math
import os
import re
from typing import Callable, NamedTuple

import harness
from course import ContinuousCourse
from exploration import bearing
from navigation import Progress
from navtrace import Sightings
from planner import route_instruction
from route_grid import path_id
from spatial import path_length
from streams import sample_history, stop_evidence
from trail import HomeGuide, Pose


class Hooks(NamedTuple):
    clock: object
    target_check: Callable
    leg_context: Callable
    different: Callable
    paired_pose: Callable
    checked_velocity: Callable
    stale_prediction: type[Exception]
    max_frame_age: float


class Step(Enum):
    NEXT = auto()
    END = auto()
    EXPIRED = auto()
    REVIEW = "recheck_course"
    FLANK = "flank_review"
    LOST = "lost"


@dataclass(frozen=True)
class Exposure:
    stamp: float
    jpeg: bytes
    picked: float
    history_ms: int
    history_count: int


def _instruction(task, instruction, native):
    if task == "vlnce" and not native:
        # Keep target-relative words such as "to the left of the door".
        instruction = re.sub(
            r"^(\s*(?:walk|move|go|proceed|head|continue|drive))\s+(?:straight|directly)(?: (?:ahead|forward))?(?= (?:to|towards?|along|until|for|on)\b)",
            r"\1",
            instruction,
            flags=re.I,
        )
        instruction = re.sub(
            r"^(\s*(?:walk|move|go|proceed|head|continue|drive))\s+straight(?: (?:ahead|forward))?\b",
            r"\1 forward",
            instruction,
            flags=re.I,
        )
    return instruction


def _track_pixel(run, stamp):
    """One exposure, one visual support. No interpolation across lost tracks."""
    growth, box = run.growth, run.box_flow
    # Keep the same confirmation boundary as check_growth's steering cue.
    # The LK box follows the original extent, while the isolated hue patch
    # can grow or shrink inside it as illumination and perspective change.
    if box and not box.lost and box.stamp == stamp and box.count >= 3:
        left, top, width, height = box.box
        x, y = left + width / 2, top + height
        source = "box_flow"
    elif (
        growth
        and growth.metric_views
        and growth.metric_views[-1][0] == stamp
        and not growth.lost
    ):
        x, y, height = growth.last[:3]
        source = "visual_growth"
    else:
        return None, None, None
    return (round(x / 0.384), round(y / 0.216)), float(height), source


def _goal_position(r, key, stamp, capture, pixel, height, track_source):
    estimate = r.goal_estimate
    xy = estimate.progress(key)
    if height:
        r.window.add(key, stamp, capture, pixel[0], height, source=track_source)
    elif pixel:
        # An OPOS bearing has no measured extent or support point.
        r.window.interrupt()
    local_xy = r.window.estimate(key, stamp)
    tier = "map" if xy and estimate.xy else "two_rays" if xy else "unknown"
    if local_xy:
        if xy and math.dist(local_xy, xy) > 0.8:
            xy, tier = None, "conflict"
        elif not xy:
            xy, tier = local_xy, "moving_track"
    return xy, tier


class SegmentProgress:
    """Per-leg visual evidence. Request reassessment without marking arrival."""

    def __init__(self):
        self.sightings = Sightings()
        self.search = harness.SearchProgress()

    def hint(self, r, pred, stamp, capture):
        c = r.c
        x = pred.get("opos")
        ray = bearing(capture, x[0]) if capture and x else None
        hint = self.sightings.update(pred, stamp, ray)
        r.visual_hint = None
        if hint:
            r.visual_hint = (
                r.j.index,
                c.feedback.track.generation,
                stamp,
                capture,
                hint,
            )
            r.record("visual_hint", stamp=stamp, pose=vars(capture), **hint)

    def observe(self, r, pred, stamp, capture):
        c = r.c
        key = (
            r.j.index,
            c.feedback.track.generation,
            r.j.current["goal"],
        )
        pixel, height, track_source = _track_pixel(r, stamp)
        if pixel is None and pred.get("visible") is not False and pred.get("opos"):
            pixel, track_source = pred["opos"], "opos"
        xy, tier = _goal_position(r, key, stamp, capture, pixel, height, track_source)
        measured = r.monitor.observe(
            key,
            stamp,
            capture,
            r.monitor.demand(stamp),
            xy,
            pixel,
            height=height,
            source=tier,
            track_source=track_source,
        )
        if not measured:
            return
        search_progress = self.search
        overlap = r.recovery_history.survey(key, capture, stamp)
        visible = pred.get("visible") is True or (
            pred.get("visible") is not False and bool(pred.get("opos"))
        )
        review = r.monitor.review(visible)
        tracked = bool(pixel or visible)
        gate, detour = self.coverage(r, key, stamp, capture, xy, tracked, overlap)
        if not review and detour:
            review = "search_detour"
            r.monitor.state = review
        r.record(
            "progress_check",
            overlap=overlap,
            search_gate=gate,
            coverage_window=search_progress.coverage if gate == "active" else None,
            tracked=tracked,
            stamp=stamp,
            pose=vars(capture).copy(),
            range_source=measured["estimate_source"],
            observer=r.window.observer(key),
            review_candidate=review,
            **measured,
        )
        if (
            review
            and not pred["stop"]
            and r.j.current["kind"] == "go"
            and r.sent
            and os.getenv("LIGHTRUA_PROGRESS", "1") != "0"
        ):
            r.brake()
            r.record(
                "progress_review",
                state=review,
                stamp=stamp,
                **(search_progress.evidence if review == "search_detour" else {}),
            )
            r.mark(
                {
                    "search_detour": "搜索方向已变化，重新定位当前目标",
                    "stalled": "持续请求平移但里程静止，重新规划",
                    "deviating": "连续远离近处目标且失去视野，核对原目标",
                    "edge_lost": "近处目标从画面边缘消失，重新观察",
                    "overshot": "经过估计目标位置且失去视野，停车重新观察",
                }[review]
            )
            return Step.REVIEW

    def coverage(self, r, key, stamp, capture, xy, tracked, overlap):
        search_progress = self.search
        gate = (
            "other_skill"
            if r.j.current["kind"] != "go" or r.watch_guide
            else "explicit"
            if r.j.current.get("native_instruction") or r.short_forward()
            else "localized"
            if xy
            else "active"
        )
        # A remembered identity persists when the target disappears.
        # Keep the lock, but monitor a blind search for loops too.
        axis = None
        if r.scan_axis:
            owner, origin, heading = r.scan_axis
            if owner != key or tracked or not capture or origin.distance(capture) > 2.5:
                r.scan_axis = None
            else:
                axis = heading
        detour = gate == "active" and search_progress.update(
            stamp, capture, tracked, overlap=overlap, axis=axis
        )
        if detour and search_progress.evidence["reason"] == "leaving_bearing":
            r.scan_axis = None
        if (
            detour
            and r.executive.landmark.identity
            and search_progress.evidence["reason"] == "new_sector"
        ):
            detour = False
            gate = "locked_transit"
        return gate, detour


class Episode:
    def __init__(self, r, task, instruction, hooks):
        self.run = r
        self.hooks = hooks
        self.clock = hooks.clock
        self.task = task
        self.tracker = hooks.target_check()
        self.progress = SegmentProgress()
        self.nav = self.leg_key = self.veto = self.anchor = None
        self.count = self.prev = 0
        self.activated = False
        self.last_prediction = None
        self.last_stop = self.retry = self.seeded = False
        native = bool(
            task == "vlnce"
            and r.j
            and not r.j.done
            and r.j.current.get("native_instruction") == instruction
            and not r.j.current.get("dispatched")
        )
        self.native = native
        self.instruction = _instruction(task, instruction, native)
        self.course = ContinuousCourse() if task == "vlnce" else None

    def begin(self):
        r, task, instruction = self.run, self.task, self.instruction
        c = r.c
        pending_approach, r.pending_approach = r.pending_approach, None
        with c.lock:
            r.check()
            r.route_hit = r.grid_deviation = False
            r.telemetry.local = instruction
            r.telemetry.pred = None
            self.token = r.bind_step()
            r.monitor = harness.Monitor()
            initial_track = c.feedback.track
            self.initial_pose = (
                Pose.from_row(initial_track.rows[-1])
                if r.drive and initial_track.rows
                else None
            )
            r.record("segment", task=task, instruction=instruction, guide=r.hint)
        r.mark("等待 LightNav · " + task)
        self.started = self.clock.monotonic()
        r.leg_frames.clear()
        r.approach_frames.clear()
        r.instance_key, r.instance_seed = r.instance_seed, None
        r.instance_frames.clear()
        r.instance_support = None
        r.endpoint_checks.clear()
        r.endpoint_pending = None
        if task != "vlnce":
            r.close_continuation()
        previous_leg, r.continuation = r.continuation, None
        self.nav = previous_leg.nav if previous_leg else None
        return pending_approach, previous_leg

    def open(self, pending_approach, previous_leg):
        r, task = self.run, self.task
        c = r.c
        if self.nav is None:
            self.nav = c.engines.open(task, lambda: c.valid(r.v))
        if r.drive and self.clock.monotonic() - self.started > 3:
            r.mark("模型已切换，重新观察")
            return False
        r.wait_authorization()
        if r.drive and (
            self.clock.monotonic() - self.started > 5
            or (r.reference and self.hooks.different(r.reference, r.frame()[1]))
        ):
            return False
        if pending_approach and task == "vlnce":
            index, generation, image, obs = pending_approach
            if (
                not c.authorized
                or r.j.index != index
                or r.reference is not image
                or c.feedback.track.generation != generation
            ):
                return
            r.prepare_approach(obs)
        r.mark(("只读预测" if not r.drive else "现场监护中") + " · " + task)
        short_leg = task == "vlnce" and r.j is not None and r.short_forward()
        self.short_leg = short_leg
        self.continuous = r.drive and not short_leg and r.j is not None
        pose = self.activate()
        if previous_leg and not self.resume(previous_leg, pose):
            return False
        self.activated = True
        r.visual_hint = None
        if self.course:
            r.mark(
                "按起点方位自主返程 · LightNav ×0.3"
                if isinstance(r.watch_guide, HomeGuide)
                else "沿记忆路线灵活接近"
                if r.watch_guide
                else "自由接近 · LightNav ×0.3"
            )
        return True

    def activate(self):
        r, task = self.run, self.task
        c = r.c
        leg_key = None
        with c.lock:
            r.check()
            r.rotated = r.exit_conflict = False
            r.exit_side, r.shared_heading = "", False
            intentional = self.native and bool(
                re.search(r"\bturn (?:left|right)\b", self.instruction, re.I)
            )
            r.progress = Progress(intentional) if r.drive and task == "vlnce" else None
            if self.native and r.drive and not r.j.start:
                stamp, jpeg = r.frame()
                pose = self.hooks.paired_pose(c.feedback.track, stamp)
                if not c.authorized or pose is None:
                    raise RuntimeError("连续导航起点缺少同步里程")
                r.j.start = r.here = r.telemetry.current = c.db.save(r.site, "连续导航起点", jpeg)
                r.remember(stamp, jpeg, "start", r.here)
                r.executive.departure = (pose, c.feedback.track.generation)
                r.checkpoint()
            r.watch_guide = r.trail.active if r.drive and task == "vlnce" else None
            r.tracking_path = path_id(r.watch_guide)
            if r.tracking_path:
                r.record(
                    "route_applied",
                    path_id=r.tracking_path,
                    planner=type(r.watch_guide).__name__,
                    map_revision=harness.revision(c.db.db, r.site),
                    distance_m=path_length(r.watch_guide.path),
                )
            r.watch_visual = (
                r.drive and task == "vlnce" and r.visual_leg and not r.watch_guide
            )
            track = c.feedback.track
            if (
                r.watch_visual
                and r.j
                and r.j.current["kind"] == "go"
                and r.executive.landmark.photo
                and r.executive.mode == "Navigate"
                and track.rows
            ):
                # A rephrased local instruction is valid on the same
                # server session. The locked goal, not the text, owns it.
                leg_key = (
                    r.j.index,
                    track.generation,
                    "go",
                    r.executive.landmark.identity,
                )
            elif r.watch_guide and r.j and track.rows:
                leg_key = (
                    r.j.index,
                    track.generation,
                    "route",
                    r.watch_guide,
                )
            self.leg_key = leg_key
            return Pose.from_row(track.rows[-1]) if leg_key else None

    def resume(self, previous, pose):
        r = self.run
        c = r.c

        def seed():
            return previous.seed(self.leg_key, pose, *r.frame()) if self.leg_key else ()

        frames = seed()
        reused = bool(frames and self.nav.alive)
        if not reused:
            self.close_socket()
            r.check()
            self.nav = c.engines.open(self.task, lambda: c.valid(r.v))
            if self.clock.monotonic() - self.started > 3:
                r.mark("模型已切换，重新观察")
                return False
            for _, image in frames:
                r.check()
                self.nav.step(image, "")
            if frames and not seed():
                return False
        if frames:
            self.seeded = True
            nav = self.nav
            r.check()
            r.leg_frames.extend(frames)
            r.record(
                "leg_context", stamps=[t for t, _ in frames], reused=reused, seq=nav.seq
            )
            r.mark(
                f"延续 LightNav 会话 · 已接收 {nav.seq} 帧"
                if reused
                else f"连接重建 · 恢复 {len(frames)} 帧行进历史"
            )
        return True

    def control(self):
        r, task, continuous = self.run, self.task, self.continuous
        start = self.clock.monotonic()
        # Ordinary navigation is one LightNav episode through model STOP.
        # Explicit short walks and tracking have separate session semantics.
        if task == "tracking":
            end = start + (24 if continuous else 8)
        elif continuous:
            end = r.deadline
        else:
            end = start + 3
        self.deadline = end
        self.next_check = start + 8
        while self.clock.monotonic() < end:
            state = self.tick()
            if state is Step.EXPIRED:
                break
            if state is Step.END:
                return
            if state is not Step.NEXT:
                return state.value
        tracker, short_leg = self.tracker, self.short_leg
        if continuous and task == "tracking":
            r.mark("连续跟随定期核验")
        elif continuous:
            raise RuntimeError("任务预算耗尽，未确认到达")
        if r.drive and short_leg and not r.sent:
            raise RuntimeError("本段未发出运动指令")
        if tracker.lost is not None:
            r.brake()
            while self.clock.monotonic() - tracker.lost < 3:
                r.frame()
                self.clock.sleep(0.05)
            return "lost"

    def tick(self):
        r = self.run
        if r.rotated or r.exit_conflict:
            return Step.REVIEW
        frame = self.acquire()
        if frame is None:
            return Step.NEXT
        if self.at_boundary(frame):
            return Step.END
        submitted = self.clock.monotonic()
        self.update_home(frame.stamp)
        pred = self.nav.step(frame.jpeg, self.instruction)
        self.last_prediction = pred
        self.last_stop = pred["stop"]
        r.check()
        now = self.clock.monotonic()
        status, capture = self.receive(frame, pred, submitted, now)
        if status:
            return status
        if r.drive and now - frame.stamp > self.hooks.max_frame_age:
            self.expired_frame(now - frame.stamp, pred)
            return (
                Step.END
                if pred["stop"] or (self.veto and self.veto.is_set())
                else Step.NEXT
            )
        if self.retry:
            r.mark("已取得新预测 · " + self.task)
            self.retry = False
        self.count += 1
        return self.control_frame(frame, pred, capture, now)

    def acquire(self):
        r = self.run
        stamp, jpeg = r.frame()
        prev = self.prev
        if stamp <= prev:
            self.clock.sleep(0.02)
            return None
        start = self.clock.perf_counter()
        history_count = 0
        if prev and not self.retry and not (self.seeded and not r.sent):
            c, task, nav = r.c, self.task, self.nav
            with c.camera.lock:
                history = [(t, p) for t, p in c.camera.frames if prev < t < stamp]
            if task == "vlnce":
                with c.lock:
                    r.check()
                    idle = r.drive and not r.sent and c.feedback.command_since is None
                history = sample_history(history, prev, stamp, stationary=idle)
            else:
                history = history[-4:]
            history_count = len(history)
            pipeline = (
                task == "vlnce" and len(history) > 1 and hasattr(type(nav), "history")
            )
            for history_stamp, image in history:
                r.check()
                r.sample_image(history_stamp, image, task, history=True)
                if not pipeline:
                    nav.step(image, "")
            if pipeline:
                nav.history([image for _, image in history], r.check)
            # A newer capture may have arrived during the history round trips.
            if history:
                with c.camera.lock:
                    if c.camera.frames and c.camera.frames[-1][0] > stamp:
                        stamp, jpeg = c.camera.frames[-1]
        self.prev = stamp
        history_ms = round((self.clock.perf_counter() - start) * 1000)
        return Exposure(stamp, jpeg, self.clock.monotonic(), history_ms, history_count)

    def at_boundary(self, frame):
        stamp, jpeg = frame.stamp, frame.jpeg
        r, task = self.run, self.task
        c = r.c
        if r.drive and task == "vlnce" and r.j:
            with c.lock:
                r.check()
                r.save_fork(stamp, jpeg)
                r.remember(stamp, jpeg)
                if r.check_route():
                    return True
        sample = r.sample_image(stamp, jpeg, task)
        near_hit = r.check_growth(stamp, sample)
        return near_hit or (r.watch_visual and r.approach_due)

    def update_home(self, stamp):
        r = self.run
        c = r.c
        if isinstance(r.watch_guide, HomeGuide) and r.sent:
            with c.lock:
                r.check()
                at = self.hooks.paired_pose(c.feedback.track, stamp)
                update = r.watch_guide.refresh(at) if at else None
                if update:
                    self.instruction = r.telemetry.local = route_instruction(update)
                    r.record("home_update", stamp=stamp, instruction=self.instruction)

    def receive(self, frame, pred, submitted, now):
        r, stamp = self.run, frame.stamp
        c = r.c
        fresh = now - stamp <= self.hooks.max_frame_age
        with c.lock:
            r.check()
            r.telemetry.predictions += 1
            r.plan = None
            capture = (
                self.hooks.paired_pose(c.feedback.track, stamp) if r.drive else None
            )
            if r.watch_visual:
                self.progress.hint(r, pred, stamp, capture if fresh else None)
            r.record(
                "prediction",
                stamp=stamp,
                prediction=pred,
                age_ms=round((now - stamp) * 1000),
                history_ms=frame.history_ms,
                history_count=frame.history_count,
                picked_age_ms=round((frame.picked - stamp) * 1000),
                prepare_ms=round((submitted - frame.picked) * 1000),
                roundtrip_ms=round((now - submitted) * 1000),
            )
            if capture and fresh:
                if self.task == "vlnce":
                    r.prepare_next(stamp, capture)
                if r.watch_visual and r.j:
                    status = self.progress.observe(r, pred, stamp, capture)
                    if status:
                        return status, capture
            if r.check_route(model_stop=pred["stop"]):
                return Step.END, capture
            if r.rotated or r.exit_conflict:
                return Step.REVIEW, capture
            return None, capture

    def expired_frame(self, age, pred):
        if self.course:
            self.course.discard()
        self.run.discard_late(age, pred, self.tracker)
        self.retry = True
        self.anchor = None

    def control_frame(self, frame, pred, capture, now):
        r, task = self.run, self.task
        c = r.c
        speed = self.hooks.checked_velocity(pred["speed"])
        if r.drive and task == "vlnce":
            warmup = 0 if self.seeded else 2
            if self.count <= warmup and not pred["stop"]:
                r.mark(f"静止建立画面历史 {self.count}/2，未下发动作")
                with c.lock:
                    r.check()
                    r.telemetry.pred = dict(**pred, limited=[0, 0, 0])
                return Step.NEXT
            if self.count == warmup + 1:
                r.mark("现场监护中 · vlnce")
        if r.watch_visual and not pred["stop"] and not pred.get("waypoints"):
            r.brake()
            return Step.REVIEW
        if self.course and not pred["stop"] and pred.get("waypoints"):
            pred, speed = self.command(pred, frame.stamp, capture)
            if speed is None:
                r.brake()
                r.mark("已走完本次预测轨迹，重新观察")
                return Step.END
        if task == "tracking":
            now = self.clock.monotonic()
            status, speed = self.tracking(pred, speed, frame, now)
            if status:
                return status
        with c.lock:
            r.check()
            r.telemetry.pred = dict(**pred, limited=[round(x, 3) for x in speed])
        if pred["stop"] and task == "vlnce":
            return self.model_stop(pred)
        if not r.drive:
            if self.count >= 5:
                raise RuntimeError("只读预览完成 · 5 次预测，未下发动作")
            return Step.NEXT
        if now >= self.deadline:
            return Step.EXPIRED
        if self.review_required():
            return Step.END
        if self.continuous:
            status = self.feedback(now, frame.jpeg)
            if status:
                return status
        try:
            return self.dispatch(frame.stamp, now, pred, speed)
        except self.hooks.stale_prediction:
            if r.exit_conflict:
                return Step.REVIEW
            self.expired_frame(self.clock.monotonic() - frame.stamp, pred)
            return Step.NEXT

    def command(self, pred, stamp, capture):
        r, course = self.run, self.course
        c = r.c
        with c.lock:
            r.check()
            rows = c.feedback.track.rows
            row = rows[-1] if r.drive and rows else None
            if (
                r.watch_visual
                and r.aim_pixel is not None
                and r.trail.generation == c.feedback.track.generation
                and capture
            ):
                pred = dict(pred, target_yaw=bearing(capture, r.aim_pixel / 0.384))
            sample = dict(pred, capture_pose=capture) if capture else pred
            speed = course.command(sample, row, r.watch_guide)
            if course.mode == "行进中对准地标":
                r.record(
                    "moving_aim",
                    stamp=stamp,
                    pixel=r.aim_pixel,
                    target_yaw=pred["target_yaw"],
                    raw=pred["speed"],
                    adjusted=speed,
                )
            if course.mode in (
                "起步转向平滑",
                "近段转向融合",
                "短转向融合",
                "交替转向平滑",
            ):
                r.record(
                    "startup_yaw"
                    if course.mode == "起步转向平滑"
                    else "yaw_damping"
                    if course.mode == "交替转向平滑"
                    else "arc_blend",
                    stamp=stamp,
                    raw=pred["speed"],
                    adjusted=speed,
                )
            pred = dict(pred, course=course.mode)
        return pred, speed

    def tracking(self, pred, speed, frame, now):
        r, tracker = self.run, self.tracker
        c = r.c
        stamp, jpeg = frame.stamp, frame.jpeg
        if pred["visible"] is None:
            raise RuntimeError("目标可见性未知")
        if not tracker.accept(pred["visible"], pred["stop"], now):
            r.brake()
            if tracker.recheck:
                return Step.END, None
            if tracker.search(now):
                return Step.LOST, None
            r.mark("跟随停车观察 · 等待连续可见")
            return None, [0, 0, 0]
        with c.lock:
            r.check()
            r.track_sighting(stamp, jpeg)
            if not c.first:
                r.tracking_first = True
                c.first = deepcopy(r.person)
            r.mark("持续跟随 · " + r.person["goal"])
        return None, speed

    def model_stop(self, pred):
        r = self.run
        if r.drive and self.short_leg and not r.sent:
            raise RuntimeError("LightNav 在起步前返回 STOP，未发运动指令")
        if (
            pred.get("apos_state") == "wait"
            and pred.get("model_stop") is False
            and self.continuous
        ):
            r.brake()
            r.await_stop()
            self.course.discard()
            r.mark("LightNav 等待 · 保持会话并取新帧")
            return Step.NEXT
        r.stops += 1
        r.mark("LightNav STOP" if self.short_leg else "LightNav STOP · 需视觉复核")
        if not r.drive:
            raise RuntimeError("预览 STOP · 尚未核实到达")
        return Step.END

    def feedback(self, now, jpeg):
        r = self.run
        c = r.c
        with c.lock:
            r.check()
            fb = c.feedback
            row = (
                fb.track.rows[-1]
                if fb.command_since is not None and fb.track.rows
                else None
            )
            pending = fb.expected_stop is not None
        anchor = self.anchor
        if row is None:
            self.anchor = None
        elif (
            anchor is None
            or math.hypot(row["x"] - anchor["x"], row["y"] - anchor["y"]) > 0.06
            or abs(math.remainder(row["yaw"] - anchor["yaw"], math.tau)) > 0.15
        ):
            self.anchor = row
        elif row["t"] - anchor["t"] >= 3:
            r.mark("底盘持续无进展，停车重新观察")
            return Step.REVIEW if self.task == "vlnce" else Step.END
        if pending:
            if self.course:
                self.course.discard()
            r.await_stop()
            return Step.NEXT
        if (
            self.task == "tracking"
            and self.tracker.good >= 2
            and self.veto is None
            and self.next_check <= now < self.deadline - 2
            and (not r.review_thread or not r.review_thread.is_alive())
        ):
            self.veto = r.start_review(self.task, self.instruction, jpeg)

    def review_required(self):
        if self.veto is not None and self.veto.is_set():
            self.run.mark("后台观察提示复核或请求失败，停车重新观察")
            return True
        return False

    def dispatch(self, stamp, now, pred, speed):
        r, course, task, veto = self.run, self.course, self.task, self.veto
        c = r.c
        with c.lock:
            r.check()
            if r.rotated or r.exit_conflict:
                return Step.REVIEW
            if r.check_route():
                return Step.END
            speed = r.departure_command(speed)
            if speed is None:
                return Step.REVIEW
            if r.yield_flank(speed, pred):
                return Step.FLANK
            if self.review_required():
                return Step.END
            speed = r.emit(speed, stamp, path=pred.get("waypoints")) or speed
            if self.native and any(speed):
                r.j.current["dispatched"] = True
            if (
                course
                and getattr(course, "refresh", True)
                and pred.get("waypoints")
                and c.feedback.track.rows
                and any(speed)
                and c.authorized
                and c.motor
            ):
                r.arm_plan(
                    course,
                    pred,
                    stamp,
                    c.feedback.track.rows[-1],
                    veto,
                    now,
                )
            record = c.feedback.track.record
            if task == "vlnce" and record and any(speed):
                record.setdefault("nav_commands", []).append(
                    dict(
                        t=self.clock.monotonic(),
                        frame=stamp,
                        run=r.trail.id,
                        target=r.hint,
                        raw=pred["speed"],
                        sent=speed,
                        course=pred.get("course"),
                        end=(pred.get("waypoints") or [None])[-1],
                    )
                )
        return Step.NEXT

    def close_socket(self):
        nav, self.nav = self.nav, None
        if nav is not None:
            nav.close()

    def handoff(self):
        r = self.run
        c = r.c
        last_stop, leg_key, veto = self.last_stop, self.leg_key, self.veto
        boundary_only = last_stop or r.approach_due
        if (
            leg_key
            and (r.route_hit or (last_stop and r.stops > 0))
            and (
                not boundary_only
                or (
                    r.j
                    and leg_key[2] == "go"
                    and r.j.index + 1 < len(r.j.steps)
                    and r.j.steps[r.j.index + 1]["kind"] == "go"
                )
            )
            and not r.grid_deviation
            and r.sent
            and r.leg_frames
            and not r.rotated
            and not r.exit_conflict
            and not (veto and veto.is_set())
            and c.valid(r.v)
            and c.feedback.track.rows
            and c.feedback.track.generation == leg_key[1]
        ):
            r.continuation = self.hooks.leg_context(
                leg_key,
                Pose.from_row(c.feedback.track.rows[-1]),
                r.leg_frames,
                nav=self.nav,
            )
            r.continuation.stop_only = boundary_only
            self.nav = None

    def publish_report(self):
        r, token, initial_pose = self.run, self.token, self.initial_pose
        c = r.c
        evidence = stop_evidence(self.last_prediction)
        if self.activated and self.task == "tracking":
            r.commit_sighting()
        if self.activated and token and token == r.bind_step():
            key = (token.step, token.generation, token.goal)
            report = r.handoff.end(
                token,
                self.last_stop,
                r.route_hit,
                r.candidates.summary(key),
                "edge_lost" if r.edge_view else r.monitor.state,
                r.monitor.travel,
                [name for i, _, name in r.replans if i == token.step],
                stamp=self.clock.monotonic(),
                plan=r.tree.executing,
            )
            if initial_pose and c.feedback.track.rows:
                end_pose = Pose.from_row(c.feedback.track.rows[-1])
                report.update(
                    displacement_m=round(initial_pose.distance(end_pose), 3),
                    yaw_change=round(
                        math.degrees(
                            math.remainder(end_pose.yaw - initial_pose.yaw, math.tau)
                        ),
                        2,
                    ),
                )
            report.update(evidence)
            report["best_observer"] = r.window.observer(key)
            report["target_range_m"] = r.monitor.rows[-1][3] if r.monitor.rows else None
            r.record("execution_report", **report)
        r.record(
            "segment_end",
            route_hit=r.route_hit,
            approach_due=self.activated and r.approach_due,
            activated=self.activated,
            predictions=self.count,
            **evidence,
        )
        r.flush()

    def finish(self, completed):
        r = self.run
        c = r.c
        try:
            with c.lock:
                r.watch_guide = None
                r.watch_visual = False
                r.progress = r.plan = None
                r.brake()
                if c.valid(r.v):
                    self.publish_report()
                    if completed:
                        self.handoff()
        finally:
            self.close_socket()


def execute(run, task, instruction, hooks):
    """Scope engine ownership, progress, cleanup and the execution report to a single call."""
    episode = Episode(run, task, instruction, hooks)
    pending, previous = episode.begin()
    completed = False
    try:
        if episode.open(pending, previous):
            result = episode.control()
            completed = True
            return result
    finally:
        episode.finish(completed)
