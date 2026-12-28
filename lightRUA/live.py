"""Supervised RGB navigation. Every worker belongs to one revocable run."""

import io
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import adapters
import approach_monitor
import boundary
import decision_runtime
import endpoint_policy
import experience
import exploration
import harness
import intent
import mission_runtime
import motion_runtime
import observation_runtime
import route_memory
import runtime_build
import segment_runtime
import task_graph
import turn_runtime
import vocabulary as vocabulary
from decision_runtime import decision_error as decision_error
from drive import Motor
from exploration import bearing
from feedback import TESTING, Feedback
from fusion import RouteVision
from local_vision import Retriever
from map_projection import MapProjection, NavigationLayer
from motor_bridge import checked_velocity
from navigation import (
    landmark_goal,
    landmark_reference,
)
from planner import Journey as Journey
from planner import (
    Places,
    archive_thumb,
    decide,
    thumb,
)
from recovery_plan import LABELS, Recovery, choose_recovery, continuous_return
from route_grid import GridGuide, build_grid, measured_loop, path_id
from rua_runtime import MissionTools
from run_contracts import NEW_VIEW, FrontInterrupted, MissionDeferred, StalePrediction
from run_journal import RunJournal, checkpoint_data, prepare_frame, recovery_text
from run_state import AttemptState, ResumePoint, Telemetry
from site_scan import SITE as SCAN_SITE
from site_scan import SiteScan
from skill_tree import SkillTree
from spatial import (
    match_sequences,
    matches_edge,
    path_length,
    retrace,
)
from streams import INTERFACE, Camera, Engines
from teaching import Teaching
from trail import (
    Guide,
    HomeGuide,
    Mark,
    Pose,
    ViewpointGuide,
    paired_pose,
    viewpoint,
)

MAX_FRAME_AGE_S = motion_runtime.MAX_FRAME_AGE_S


def link_up():
    """Linux physical carrier. Unknown does not substitute for SDK feedback."""
    try:
        return bool(int((Path("/sys/class/net") / INTERFACE / "carrier").read_text()))
    except (OSError, ValueError):
        return None


class TargetCheck:
    def __init__(self):
        self.good = 0
        self.recheck = False
        self.lost = None

    def accept(self, visible, stop, now):
        if visible is False:
            if self.lost is None:
                self.lost = now
        else:
            if self.lost is not None and visible is True:
                self.recheck = True
            self.lost = None
        self.good = self.good + 1 if visible is True and not stop else 0
        return self.good >= 2 and not self.recheck

    def search(self, now):
        return self.lost is not None and now - self.lost >= 3


def different(a, b):
    def small(x):
        with Image.open(io.BytesIO(x)) as im:
            return np.asarray(im.resize((32, 18)).convert("L"), dtype=float)

    return np.abs(small(a) - small(b)).mean() > 22


class LegContext:
    """Carry recent approach images across a stationary visual check, never predictions."""

    def __init__(self, key, pose, frames, nav=None):
        self.nav = nav
        self.stationary = None
        self.verified_next = None
        self.stop_only = False
        self.key = key
        self.pose = pose
        self.frames = tuple(frames)[-16:]

    def seed(self, key, pose, stamp, jpeg):
        if key != self.key or self.stop_only:
            if not (
                self.verified_next is not None
                and self.stationary
                and self.nav
                and self.nav.alive
                and key[:3] == (self.verified_next, self.key[1], "go")
                and key[0] == self.key[0] + 1
                and self.key[2] == "go"
            ):
                return ()
        if not self.frames or pose is None:
            return ()
        if len(self.frames) < 8 and not (self.nav and self.nav.alive):
            return ()

        # A LightNav session has a fixed video grid. Never prepend archive
        # thumbnails or a previous camera resolution to live video.
        def size(p):
            with Image.open(io.BytesIO(p)) as im:
                return im.size

        current = size(jpeg)
        if any(size(p) != current for _, p in self.frames):
            return ()
        t = self.frames[-1][0]
        # Compare the two stopped views. Motion between the final inference
        # and braking can be substantial, even on a normal approach.
        ref_t, pic = self.stationary or self.frames[-1]
        if (
            not 0 < stamp - t <= 45
            or stamp < ref_t
            or size(pic) != current
            or pose.distance(self.pose) > 0.2
            or abs(math.remainder(pose.yaw - self.pose.yaw, math.tau)) > 0.15
            or different(pic, jpeg)
        ):
            return ()
        return self.frames


def trial_speed(speed):
    x, y, w = speed
    if not (x >= 0.04 and abs(y) <= 0.06 and abs(w) <= 0.18):
        raise RuntimeError("预测不符合短直行条件，不执行转向或侧移")
    return [min(x, 0.10), 0.0, 0.0]


class LinkHold:
    """Quiesce one motor bridge without blocking the browser's supervision pulses."""

    def __init__(self, motor, now, row, reason):
        self.since = now
        self.row = row.copy() if row else None
        self.point = None
        self.reason = reason
        self.seen = self.retry = 0
        self.gap = False
        self.motor = motor
        self.failed = False
        self.stopper = threading.Thread(target=self.stop, daemon=True)
        self.stopper.start()

    def stop(self):
        try:
            if self.motor:
                self.motor.close()
        except Exception:
            self.failed = True


class Live:
    def __init__(self, path, enabled=False, trial_only=False):
        self.lock = threading.RLock()
        self.feedback = Feedback(
            self.lock, None if path == ":memory:" else Path(path).parent / "trials"
        )
        self.db = Places(path)
        self._map = MapProjection(self.db)
        self.teach = Teaching(self.db.db)
        self.vision = Retriever(None) if path == ":memory:" else Retriever()
        self.use_lotis = path != ":memory:"
        self.use_world = path != ":memory:" and os.getenv("LIGHTRUA_WORLD", "1") == "1"
        self._last_telemetry = Telemetry()
        self.camera = Camera()
        self.engines = Engines()
        self.enabled = enabled and not trial_only
        self.trial_only = trial_only
        self.run_ready = False
        self.motor = None
        self.fault = ""
        self.stop_fault_at = None
        self.stop_fault_run = None
        self.closing_process = None
        self.worker = None
        self._finished_report = ({}, None)
        self.active = False
        self.version = uuid.uuid4().hex
        self.owner = None
        self.last_seen = self.last_beat = self.pulse = 0
        self.last_pulse_info = None
        self.site = "默认场地"
        self.first = None
        self.driving = False
        self.log = deque(maxlen=50)
        self.status = "待命"
        self.text = ""
        self.authorized = False
        self.paused = False
        self.paused_run = None
        self.reconnecting = None
        self.scan = SiteScan.open(self, path)

    def note(self, message):
        self.status = message
        self.log.append(datetime.now().strftime("%H:%M:%S") + "  " + message)
        if self.active and self.worker and self.worker.v == self.version:
            self.worker.record("status", message=message)

    def valid(self, version):
        return self.active and self.reconnecting is None and version == self.version

    def check(self, version):
        if not self.valid(version):
            raise InterruptedError()

    def mark(self, version, text):
        with self.lock:
            self.check(version)
            if self.status != text:
                self.note(text)

    def hold_link(self, reason):
        """Revoke all worker outputs. The tab still owns the supervised mission."""
        if self.reconnecting:
            return True
        r = self.worker
        now = time.monotonic()
        if not (
            self.active
            and self.driving
            and self.authorized
            and self.owner
            and self.run_ready
            and now - self.last_beat <= 0.45
            and not self.trial_only
            and not self.fault
            and isinstance(r, Run)
            and not r.front_hold
            and r.j
            and not r.j.done
        ):
            return False
        track = self.feedback.track
        r.plan = r.telemetry.pred = None
        r.v = None
        self.reconnecting = LinkHold(self.motor, now, track.last_sample, reason)
        self.motor = None
        self.feedback.stopped_command()
        # Capture after revoking motion and starting the bridge stop. A late
        # model result or old worker cleanup cannot change this recovery point.
        self.reconnecting.point = ResumePoint.capture(r)
        r.record("link_wait", reason=reason, generation=track.generation)
        r.retire(reason)
        self._last_telemetry = r.telemetry.reconnect(self.reconnecting.point.mission)
        self._finished_report = r.report()
        r.checkpoint()
        self.note(
            reason
            + " · 等待恢复，停车待核实 · 监护持续且画面与静止反馈恢复后自动重规划"
        )
        return True

    def check_bridge(self):
        h = self.reconnecting
        h.stopper.join()
        if h.failed:
            self.fault = "停车无法确认，请立即接管并检查底盘"
            self.stop_fault_at = time.monotonic()
            self.closing_process = h.motor.proc
        self.reconnecting = None

    def poll_link(self, now):
        h = self.reconnecting
        point = h.point
        mission = point.mission
        r = self.worker
        fb = self.feedback
        tr = fb.track
        if not self.owner or not self.authorized or now - self.last_beat > 0.45:
            self.finish("监护页失联，已取消自动恢复")
            return
        if h.stopper.is_alive():
            return
        if h.failed:
            self.finish("底盘未确认停车，进度已记录")
            return
        if now > point.deadline:
            self.finish("任务预算已用尽，保留断点")
            return
        if (
            fb.trip is None
            or tr.invalid_generation > fb.trip
            or (tr.rows and tr.rows[-1]["mode"] != 3)
        ):
            self.finish("底盘状态改变，取消自动恢复，已记录进度")
            return
        if link_up() is False:
            return
        if now >= h.retry:
            h.retry = now + 2
            try:
                if self.camera.proc is None:
                    self.camera.start()
                if fb.proc is None:
                    fb.start()
            except OSError:
                return
        try:
            stamp, _ = self.camera.latest()
        except RuntimeError:
            return
        if not (
            h.since < h.seen <= stamp
            and now - h.seen <= 0.75
            and tr.ready(now)
            and len(tr.rows) >= 16
            and tr.rows[-16]["t"] > h.since
            and fb.expected_stop is None
            and not r.is_alive()
        ):
            return
        row = tr.rows[-1]
        if not h.row or row["pub"] != h.row["pub"] or row["source"] <= h.row["source"]:
            self.finish("底盘反馈来源或时间改变，已保留任务进度")
            return
        reset = fb.trip != tr.generation
        if reset and (
            mission.parked_goal()
            or mission.j.current["kind"] not in ("go", "revisit", "return")
        ):
            self.finish("里程参考已改变，无法沿用原近景或相对动作，已保留进度")
            return
        # A watchdog epoch change invalidates every command. Only retain the
        # route frame on a short, physically consistent sample dropout.
        bridge = (
            reset
            and h.reason == "里程断流"
            and tr.fault_age_ms is not None
            and tr.fault_age_ms <= 500
            and mission.trail.generation == fb.trip == tr.generation - 1
            and tr.bridges_gap(h.row)
        )
        reset = reset and not bridge
        r.record(
            "link_restored",
            elapsed=round(now - h.since, 2),
            new_frame=reset,
            retained_frame=bridge,
        )
        if reset:
            r.record("finish", message="里程参考系变化，从已存地点重新定位")
        r.flush()
        try:
            remaining = (
                self.db.recovery(point.site, mission.trail.id) if reset else None
            )
            fb.begin_drive()
        except ValueError as exc:
            self.finish("已保留任务进度 · " + str(exc))
            return
        self.check_bridge()
        if reset:
            self.first = deepcopy(point.first)
        fresh = Run(self, None if reset else point)
        if bridge:
            fresh.bridge_gap(tr.generation)
        if remaining:
            fresh.j = remaining
            fresh.record("restored", source=mission.trail.id)
        fresh.deadline = point.deadline
        fresh.telemetry = self._last_telemetry.reconnect(fresh)
        self.worker = fresh
        self.note("通信与静止反馈已恢复 · 从新画面重新规划剩余任务")
        fresh.start()

    def finish(self, message, *, lost_link=False):
        held = self.reconnecting.point if self.reconnecting else None
        if self.reconnecting:
            self.check_bridge()
        worker = self.worker if self.active else None
        gap = (
            round((time.monotonic() - self.last_beat) * 1000)
            if self.last_beat and "失联" in message
            else None
        )
        if lost_link and worker:
            worker.record("link_down", interface=INTERFACE)
        self.active = False
        self.authorized = False
        self.last_beat = 0
        self.version = uuid.uuid4().hex
        clear_prediction = self.driving or "预览" not in message
        self.driving = False
        self.run_ready = False
        self.feedback.stopped_command()
        if self.motor:
            try:
                self.motor.close()
            except Exception:
                detail = getattr(self.motor, "fault", None)
                self.fault = "停车无法确认，请立即用遥控器接管并检查底盘"
                if isinstance(detail, str) and detail:
                    self.fault += " · " + detail
                    if "Move failed rc=3104" in detail:
                        self.fault += " · 底盘请求超时，请检查网线和连接"
                self.stop_fault_at = time.monotonic()
                self.closing_process = self.motor.proc
            self.motor = None
        if self.fault:
            if lost_link:
                self.fault = f"{INTERFACE} 链路中断 · " + self.fault
            self.paused_run = None
            self.paused = False
        self.note(self.fault or message)
        if isinstance(worker, Run):
            worker.retire(self.fault or message)
        if worker and worker.drive:
            worker.commit_sighting()
            if self.fault and self.stop_fault_at is not None:
                self.stop_fault_run = (worker.site, worker.trail.id)
            if gap is not None:
                worker.record(
                    "monitor_gap", gap_ms=gap, last_pulse=self.last_pulse_info
                )
            worker.record("finish", message=self.fault or message)
            worker.flush()
        if isinstance(worker, Run):
            if self.paused:
                self.paused_run = held or ResumePoint.capture(worker)
            # The tab may retain the first person across tasks. Neither it
            # nor the displayed plan may remain writable by the old worker.
            self.first = deepcopy(held.first if held else self.first)
            if not held:
                self._last_telemetry = deepcopy(worker.telemetry)
                self._finished_report = worker.report()
            self.worker = None
        if clear_prediction:
            self._last_telemetry.pred = None

    def check_late_stop(self, now):
        # Late telemetry can prove current standstill, not retroactively ACK a stop.
        if (
            self.stop_fault_at is None
            or self.active
            or self.motor
            or self.feedback.expected_stop is not None
        ):
            return
        if self.closing_process is not None and self.closing_process.poll() is None:
            return
        track = self.feedback.track
        if (
            len(track.rows) < 16
            or track.rows[-16]["t"] <= self.stop_fault_at
            or not track.ready(now)
        ):
            return
        self.fault = ""
        self.stop_fault_at = self.closing_process = None
        self.version = uuid.uuid4().hex
        self.note("底盘反馈已恢复静止 · 上次任务已中断，请重新下发")
        if self.stop_fault_run:
            site, run = self.stop_fault_run
            self.stop_fault_run = None
            try:
                self.db.note_late_stop(site, run, track.rows[-1]["t"])
            except sqlite3.Error:
                self.note("底盘已恢复静止，上次任务已中断，未能补记静止反馈")

    def tick(self):
        with self.lock:
            now = time.monotonic()
            if (
                self.active
                and self.driving
                and not self.reconnecting
                and link_up() is False
            ):
                if self.hold_link("底盘链路中断"):
                    return
                self.finish(
                    f"{INTERFACE} 链路中断，任务终止，请现场核实停车",
                    lost_link=True,
                )
                return
            try:
                if self.reconnecting:
                    fb = self.feedback
                    fb.drain(now)
                    fb.track.check(now)
                    if not fb.track.rows:
                        self.reconnecting.gap = True
                    elif self.reconnecting.gap:
                        self.reconnecting.gap = False
                        if fb.expected_stop and not fb.track.ready(now):
                            # A silent sensor cannot report motion or a verified stop.
                            fb.expected_stop = now
                if not self.reconnecting or not self.reconnecting.gap:
                    requested = self.feedback.expected_stop
                    self.feedback.check(now)
                    if (
                        requested is not None
                        and self.feedback.expected_stop is None
                        and self.active
                        and not self.reconnecting
                        and isinstance(self.worker, Run)
                    ):
                        self.worker.confirm_stop(requested, now)
            except RuntimeError as exc:
                self.fault = str(exc)
                self.stop_fault_at = now
                self.finish(self.fault)
            self.check_late_stop(now)
            if self.teach.active:
                try:
                    self.teach.sample(self.camera, self.feedback.track, now)
                except (sqlite3.Error, ValueError, OSError):
                    self.teach.end("保存失败，请检查本机存储")
            if self.owner and now - self.last_seen > 5:
                self.teach.end("页面失联，停止采集")
                if self.active or self.motor:
                    self.finish("控制页失联，已停止")
                else:
                    self.version = uuid.uuid4().hex
                self.camera.close()
                self.feedback.close()
                self.owner = None
                self.first = self.worker = None
                self._finished_report = ({}, None)
                self.paused_run = None
                self.paused = False
            if not self.active:
                return
            if self.reconnecting:
                self.poll_link(now)
                return
            stage = "相机"
            try:
                self.camera.latest()
                if self.driving:
                    stage = "里程反馈"
                    self.feedback.guard(now)
                if self.authorized and now - self.last_beat > 0.45:
                    self.finish("监护页失联，任务已终止，请核实停车")
                    return
                if self.motor:
                    stage = "底盘通信"
                    self.motor.check()
                    stage = "轨迹控制"
                    if self.worker and self.driving:
                        if not self.worker.front_hold and not self.worker.check_route():
                            self.worker.control_tick(now)
            except Exception as exc:
                detail = type(exc).__name__
                if stage == "里程反馈" and isinstance(exc, RuntimeError):
                    track = self.feedback.track
                    detail = track.fault or str(exc)
                    if self.worker:
                        view = track.view(now)
                        self.worker.record(
                            "feedback_fault",
                            reason=detail,
                            mode=view["mode"],
                            age_ms=view["age_ms"]
                            if view["age_ms"] is not None
                            else track.fault_age_ms,
                            generation=track.generation,
                            expected_generation=self.feedback.trip,
                        )
                if (
                    stage == "相机"
                    and isinstance(exc, RuntimeError)
                    and self.hold_link("相机断流")
                ):
                    return
                if (
                    stage == "里程反馈"
                    and self.feedback.trip != self.feedback.track.generation
                    and self.hold_link("里程断流")
                ):
                    return
                self.finish(f"{stage}异常（{detail}），已终止任务，请现场核实停车")

    def spatial_view(self, selected=None):
        with self.lock:
            worker = self.worker
            layer = None
            if self.reconnecting:
                # Keep the route selected without publishing an old pose or plan.
                selected = self.reconnecting.point.mission.trail.id
                layer = NavigationLayer()
            elif (
                self.active
                and self.driving
                and isinstance(worker, Run)
                and worker.site == self.site
            ):
                selected = worker.trail.id
                layer = NavigationLayer.capture(
                    self.feedback.track,
                    worker.trail,
                    worker.plan,
                    worker.grid if worker.j and worker.grid_step == worker.j.index else None,
                    [worker.here, *worker.observed_path] if worker.observed_path else (),
                    time.monotonic(),
                )
            view = self._map.read(self.site, selected, layer)
            return self.scan.decorate(view) if self.scan else view

    def _memory_snapshot(self):
        return dict(
            graph=self.db.view(self.site),
            long_memory=self.db.store.summary(self.site),
            passages=self.db.edges(self.site),
        )

    def pulse_receipt(self, tab):
        with self.lock:
            if self.owner == tab:
                self.last_seen = time.monotonic()
            return dict(version=self.version, authorized=self.authorized)

    def snapshot(self, tab, *, memory=True):
        with self.lock:
            if self.owner == tab:
                self.last_seen = time.monotonic()
            try:
                stamp, _ = self.camera.latest()
                age = round((time.monotonic() - stamp) * 1000)
            except RuntimeError:
                age = None
            worker = self.worker
            if isinstance(worker, Run) and worker.site == self.site and not self.reconnecting:
                diagnostics, execution = worker.report()
                telemetry = worker.telemetry
            else:
                diagnostics, execution = deepcopy(self._finished_report)
                telemetry = self._last_telemetry
            return dict(
                site=self.site,
                age=age,
                odom=self.feedback.snapshot(),
                teaching=(
                    dict(active=False, training=False, goals=[], suspended=True)
                    if self.active or self.paused or self.driving
                    else self.teach.snapshot(self.site)
                ),
                connected=self.camera.proc is not None,
                reconnecting=bool(self.reconnecting),
                build_id=runtime_build.LOADED,
                error=self.fault or self.camera.error,
                interface=INTERFACE,
                carrier=link_up(),
                version=self.version,
                readonly=self.owner not in (None, tab),
                enabled=self.enabled,
                trial_only=self.trial_only,
                run_ready=self.run_ready,
                driving=self.driving,
                authorized=self.authorized,
                active=self.active,
                status=self.status,
                text=self.text,
                **telemetry.snapshot(),
                models=dict(plan=adapters.MODEL, observe=adapters.MODEL),
                log=list(self.log),
                harness=dict(
                    version="4.0",
                    front=self.camera.proximity.read(time.monotonic()).level
                    if self.camera.proc and self.camera.proximity
                    else None,
                    layer=self.scan.layer_state
                    if self.scan and self.site == SCAN_SITE
                    else "absent",
                    **diagnostics,
                ),
                **self._memory_snapshot() if memory else {},
                execution=execution,
                route_key=self.db.last_frame(self.site),
                scan_key=self.scan.version
                if self.scan and self.site == SCAN_SITE
                else None,
                matcher=self.vision.backend,
                engine=self.engines.task,
                paused=self.paused,
            )

    def command(
        self,
        action,
        tab,
        text="",
        site="",
        version=None,
        pulse=0,
        sent_ms=None,
        frame_stamp=None,
    ):
        with self.lock:
            if action in ("authorize", "heartbeat", "hold"):
                if (
                    not self.driving
                    or self.owner != tab
                    or version != self.version
                    or pulse <= self.pulse
                    or not self.run_ready
                    or sent_ms is None
                    or not -50 <= time.time() * 1000 - sent_ms <= 300
                ):
                    return
                now = time.monotonic()
                if self.authorized and now - self.last_beat > 0.45:
                    self.finish("监护页失联，任务已终止")
                    return
                if not self.authorized and action != "authorize":
                    return
                self.last_pulse_info = dict(
                    pulse=pulse, sent_ms=sent_ms, received_ms=round(time.time() * 1000)
                )
                self.pulse = pulse
                self.last_beat = now
                if not self.authorized:
                    self.note("已确认启动 · 请保持监护")
                self.authorized = True
                if action == "hold":
                    if not self.hold_link("监护画面中断"):
                        self.finish("监护画面中断，已停止")
                    elif self.reconnecting:
                        self.reconnecting.seen = 0
                elif self.reconnecting and frame_stamp is not None:
                    self.reconnecting.seen = frame_stamp
                return
            if action in ("stop", "disconnect"):
                self.teach.end("现场中断采集")
                if not self.driving and self.feedback.expected_stop is None:
                    self.feedback.track.abort("记录被现场操作员终止")
                self.finish("已停止")
                self.paused = False
                self.paused_run = None
                if action == "disconnect":
                    self.camera.close()
                    self.feedback.close()
                    self.first = self.owner = self.worker = None
                    self._finished_report = ({}, None)
                return
            if version is not None and version != self.version:
                raise ValueError("状态已变，请检查任务")
            if self.owner not in (None, tab):
                raise ValueError("另一个页面正在使用相机")
            if self.teach.training():
                raise ValueError("本机正在离线训练，请等待完成")
            if action.startswith("teach_"):
                text = text.strip()
                if (
                    self.active
                    or self.motor
                    or self.paused
                    or self.fault
                    or self.feedback.expected_stop is not None
                    or self.feedback.track.phase in TESTING
                ):
                    raise ValueError("请先结束任务和里程记录，等待停车核验")
                if action == "teach_train":
                    self.teach.train(self.site, text)
                elif action == "teach_start" and not self.teach.active:
                    if (
                        not self.feedback.track.rows
                        or self.feedback.track.rows[-1]["mode"] != 3
                        or time.monotonic() - self.feedback.track.rows[-1]["t"] > 0.2
                    ):
                        raise ValueError("请先连接里程并确认运动模式")
                    try:
                        self.camera.latest()
                    except RuntimeError:
                        raise ValueError("请先连接相机") from None
                    self.teach.begin(
                        self.site, text, self.feedback.track, time.monotonic()
                    )
                    self.owner = tab
                    self.last_seen = time.monotonic()
                elif not self.teach.active:
                    raise ValueError("尚未开始采集")
                elif action == "teach_end":
                    self.teach.end("已结束采集", True)
                else:
                    self.teach.mark(action[6:])
                self.version = uuid.uuid4().hex
                return
            if self.teach.active:
                raise ValueError("请先结束示范采集")
            if action in ("odometry", "record", "end_record", "odom_off"):
                if self.active or self.feedback.expected_stop is not None:
                    raise ValueError("请先结束任务并等待停稳")
                if action == "odometry":
                    self.feedback.start()
                elif action == "record":
                    self.feedback.track.begin(time.monotonic())
                elif action == "end_record":
                    self.feedback.track.abort("手动结束记录")
                else:
                    self.feedback.close()
                    if not self.camera.proc:
                        self.owner = None
                if action != "odom_off":
                    self.owner = tab
                    self.last_seen = time.monotonic()
                self.version = uuid.uuid4().hex
                return
            if not self.driving and self.feedback.track.phase in TESTING:
                raise ValueError("请先结束遥控记录")
            if self.trial_only and self.driving:
                raise ValueError("请先停止短试")
            if action == "pause" and self.active:
                self.paused = True
                self.finish("已暂停，继续时重新核验当前画面")
                return
            if action in ("camera", "clear", "unload", "site"):
                if self.active:
                    raise ValueError("请先停止任务")
                if action == "camera":
                    self.camera.start()
                    adapters.warm_dns()
                    self.feedback.start()
                    self.owner = tab
                    self.last_seen = time.monotonic()
                elif action == "unload":
                    self.engines.close()
                else:
                    if not site.strip() or len(site) > 40:
                        raise ValueError("请填写场地名")
                    if action == "clear":
                        if site != self.site:
                            raise ValueError("请确认场地")
                        self.db.clear(self.site)
                        self.teach = Teaching(self.db.db)
                        self.vision.reset()
                    self.site = site.strip()
                    self.first = self.paused_run = self.worker = None
                    self.paused = False
                    self._last_telemetry = Telemetry()
                    self._finished_report = ({}, None)
                    self.log.clear()
                    self.text = ""
                    self.note("地点记忆已清除" if action == "clear" else "已切换场地")
                self.version = uuid.uuid4().hex
                return
            if action in ("drive", "preview") and re.fullmatch(
                r"继续(?:完成)?(?:上次|上一个|之前的)?任务[。！!]?", text.strip()
            ):
                if (
                    not self.paused
                    or not self.paused_run
                    or self.paused_run.site != self.site
                ):
                    raise ValueError(
                        "当前会话没有暂停的任务，请写明剩余步骤和重访地点编号"
                    )
                if self.paused_run.drive != (action == "drive"):
                    raise ValueError("请以原任务的实机或预览模式继续")
                action = "resume"
            old = self.paused_run if action == "resume" and self.paused else None
            if old:
                if old.site != self.site:
                    raise ValueError("请在原场地继续")
                text = old.text
                action = "drive" if old.drive else "preview"
            recovery = None
            if (
                not old
                and action in ("preview", "drive")
                and text.startswith("恢复任务 ")
            ):
                found = re.fullmatch(r"恢复任务 ([0-9a-f]{32}) · .+", text, re.DOTALL)
                if not found or self.active:
                    raise ValueError("请在空闲时从当前场地的任务回放载入剩余路线")
                recovery = self.db.recovery(self.site, found[1])
                if text != recovery_text(found[1], recovery.steps):
                    raise ValueError("恢复草稿已更改，请重新载入或作为新任务输入")
            if action == "trial":
                if not self.trial_only or self.active or self.fault:
                    raise ValueError("现场短试入口未启用或设备忙")
                text = "仅一次低速直行短试"
            if action not in ("preview", "drive", "trial") or not text.strip():
                raise ValueError("请输入任务")
            if action == "drive" and (not self.enabled or self.fault):
                raise ValueError("未开启实机入口或底盘故障")
            try:
                self.camera.latest()
            except RuntimeError as exc:
                raise ValueError(str(exc)) from None
            if self.active:
                self.finish("新任务接管，旧结果已失效")
            if self.fault:
                raise ValueError(self.fault)
            if action in ("drive", "trial"):
                if link_up() is False:
                    raise ValueError(f"{INTERFACE} 链路中断，请检查网线")
                self.feedback.begin_drive()
            self.owner = tab
            self.last_seen = time.monotonic()
            self.active = True
            self.paused = False
            self.paused_run = None
            self.driving = action in ("drive", "trial")
            self.pulse = self.last_beat = 0
            self.last_pulse_info = None
            self.version = uuid.uuid4().hex
            self.text = text
            self._last_telemetry = Telemetry()
            self.note(
                "启动实机任务，预检后请确认启动" if self.driving else "启动只读预览"
            )
            self._finished_report = ({}, None)
            self.worker = Run(self, old)
            if recovery:
                self.worker.j = recovery
                self.worker.record("restored", source=found[1])
            self.worker.start()

    def close(self):
        with self.lock:
            self.teach.close()
            self.finish("已关闭")
            self.camera.close()
            self.feedback.close()
            if self.scan:
                self.scan.close()
            self.db.close()
        self.engines.close()


class Run(threading.Thread, AttemptState):
    def __init__(self, c, old=None):
        threading.Thread.__init__(self, daemon=True)
        self.c = c
        self.v = c.version
        self.site = c.site
        self.text = c.text
        self.drive = c.driving
        if isinstance(old, Run):
            with c.lock:
                old = ResumePoint.capture(old)
        if old:
            mission, c.first = old.restore(self.site, self.drive)
            AttemptState.__init__(self, **vars(mission))
            self.handoff.epoch = old.epoch
            if self.j:
                self.telemetry.index = self.j.index
                self.telemetry.current = self.here
                self.telemetry.steps = deepcopy(self.j.steps)
        else:
            AttemptState.__init__(self)
        self.deadline = time.monotonic() + 1800
        self.picture_ids = list(
            dict.fromkeys(
                int(k)
                for k in re.findall(
                    r"(?:地点|画面|图片|照片)\s*[#＃]?\s*(\d+)", self.text
                )
            )
        )

        self.journal = RunJournal(self.site, self.trail.id, self.drive)
        self.decisions = decision_runtime.Session(old.decisions if old else None)
        self.route_vision = RouteVision()
        self.route_vision.disabled = not c.use_lotis
        self.archive_history = os.getenv("LIGHTRUA_ARCHIVE_HISTORY") == "1"
        self.prefetch_path = (
            c.db.db.execute("pragma database_list").fetchone()[2]
            if self.drive and os.getenv("LIGHTRUA_PREFETCH", "1") != "0"
            else ""
        )
        self.tools = MissionTools(self)
        self.tree = SkillTree()
        self.record(
            "resume" if old else "start",
            build_id=runtime_build.LOADED,
            text=self.text,
            model=adapters.MODEL,
            reasoning_policy=adapters.reasoning_policy(),
        )

    def retire(self, reason):
        """Revoke background work under the live lock before handing off."""
        self.plan = self.last_twist = None
        self.prefetch.close()
        for call_id, name in self.calls_in_flight.items():
            self.record("cloud_cancel", call_id=call_id, tool=name)
        self.calls_in_flight.clear()
        if self.handoff.active and self.diagnostics.get("verdict") != "verified":
            self.record("goal_interrupted", reason=reason)
        self.handoff.cancel()

    def report(self):
        return self.journal.snapshot(), deepcopy(self.executive.context())

    def bind_step(self):
        if not self.j or self.j.done or not hasattr(self, "handoff"):
            return
        j = self.j
        goal, kind = j.current["goal"], j.current["kind"]
        match = landmark_reference(goal) if kind == "go" else None
        before = self.handoff.active
        token = self.handoff.bind(
            self.trail.id,
            self.v,
            j.index,
            self.c.feedback.track.generation,
            kind,
            goal,
            match[0] if match else None,
            j.destination(),
        )
        if token != before:
            self.reflection = None
            self.record(
                "subgoal",
                epoch=token.epoch,
                generation=token.generation,
                task_kind=kind,
                goal=goal,
                relation=token.relation,
                destination=token.destination,
                criterion="身份和到达双帧核验"
                if kind in ("go", "revisit", "return")
                else kind,
            )
            if kind == "go" and self.drive:
                try:
                    with self.c.lock:
                        self.reflection = experience.reflection(
                            self.c.db.db, self.site, self.trail.id, goal
                        )
                    if self.reflection:
                        self.record("experience_loaded", **self.reflection)
                except (sqlite3.Error, ValueError, TypeError, KeyError):
                    self.record("experience_unavailable")
        return token

    @property
    def pending(self):
        return self.journal.events

    @property
    def pending_rgb(self):
        return self.journal.images

    @property
    def diagnostics(self):
        return self.journal.diagnostics

    def record(self, kind, **data):
        with self.c.lock:
            owner = getattr(getattr(self, "handoff", None), "active", None)
            step = self.telemetry.index
            self.journal.record(kind, step, data, owner, getattr(self, "bound_objects", None))

    def checkpoint(self):
        with self.c.lock:
            if self.drive and self.j and self.j.start:
                self.record("checkpoint", **checkpoint_data(self.journal.run, self.j))
                self.flush()

    def sample_image(self, stamp, jpeg, task, *, review=None, history=False):
        # Encode outside the live lock. A transition while encoding must not
        # attach the exposure to a new odometry generation or goal.
        c = self.c
        with c.lock:
            if not self.drive or not c.authorized or task != "vlnce":
                return
            generation = c.feedback.track.generation
            token = self.handoff.active
            step = self.j.index if self.j else None
        pic, metadata = prepare_frame(jpeg, review, not history or self.archive_history)
        with c.lock:
            self.check()
            track = c.feedback.track
            if (
                not c.authorized
                or generation != track.generation
                or token is not self.handoff.active
                or step != (self.j.index if self.j else None)
            ):
                return
            if metadata:
                self.record("review_frame", stamp=stamp, **metadata)
            self.journal.image(stamp, pic)
            if self.watch_visual and self.j and not history and not review:
                if (
                    self.instance_key
                    and self.instance_key[:2] == (step, generation)
                    and len(self.instance_frames) < 48
                ):
                    self.instance_frames.append((stamp, pic))
                pose = paired_pose(track, stamp)
                if pose:
                    self.approach_frames.append((step, generation, stamp, pose, pic))
            if self.watch_visual or self.watch_guide:
                self.leg_frames.append((stamp, jpeg))
        return pic

    def flush(self):
        with self.c.lock:
            try:
                self.journal.flush(self.c.db)
            except (sqlite3.Error, ValueError, TypeError):
                if self.c.worker is self:
                    self.c.log.append("任务记录写入失败，本段回放可能不完整")

    def check(self):
        self.c.check(self.v)
        if self.front_hold:
            raise FrontInterrupted(self.front_hold, self.front_trip)
        if time.monotonic() > self.deadline:
            raise MissionDeferred("30 分钟任务预算已用尽")

    def mark(self, msg):
        self.c.mark(self.v, msg)

    def frame(self):
        self.check()
        try:
            return self.c.camera.latest()
        except RuntimeError:
            with self.c.lock:
                self.check()
                if self.c.hold_link("相机断流"):
                    raise InterruptedError() from None
            raise

    def frame_after(self, stamp):
        # RPC capture and the controller run at different rates.
        for _ in range(40):
            current = self.frame()
            if current[0] > stamp:
                return current
            self.clock.sleep(0.02)
        raise RuntimeError("观察时未取得新帧，保持停车")

    def remember(self, stamp, jpeg, event="sample", node=None):
        # Caller holds the controller lock. Pair with the capture, not the later API response.
        c = self.c
        if (
            not self.drive
            or not c.authorized
            or not self.j
            or self.j.current["kind"] in ("follow", "recall")
        ):
            return
        track = c.feedback.track
        pose = paired_pose(track, stamp)
        if pose is None:
            # An unpaired sample cannot establish a position. The motion guard
            # independently checks stream freshness before any motor command.
            return
        self.trail.bind(track.generation)
        for epoch, ray in self.pending_rays:
            if epoch == track.generation:
                c.db.spatial.note(*ray)
        self.pending_rays.clear()
        if not self.trail.points and not self.sent and event != "place":
            event, node = "start", self.j.start or self.here
        elif self.trail.active and event == "sample":
            event = "back"
        before = len(self.trail.points)
        self.trail.capture(c.db, self.site, pose, jpeg, event, node)
        if len(self.trail.points) > before:
            if c.scan:
                c.scan.retain(self.site, self.trail.id, self.trail.points[-1].id, jpeg)
            self.record(
                "frame",
                key=self.trail.points[-1].id,
                event=event,
                stamp=stamp,
                pose=vars(pose),
            )
            if (
                event == "sample"
                and self.watch_visual
                and any(s["kind"] == "go" for s in self.j.steps[self.j.index + 1 :])
            ):
                self.survey_samples.append((self.j.index, self.trail.points[-1], stamp))
            if node and event in ("start", "place", "passage"):
                key = self.trail.points[-1].id
                pic = c.db.keyframe(self.site, key)
                alias = c.db.spatial.associate(self.site, self.trail.id, key, node, pic)
                if alias:
                    self.record(
                        "map_correspondence", frame=key, node=node, anchor=alias
                    )
                c.db.spatial.index(self.site, self.trail.id, key, node, pic)
            if event in ("place", "passage") and node:
                previous = next(
                    (m.node for m in reversed(self.trail.points[:-1]) if m.node), None
                )
                guide = self.trail.active
                if guide:
                    chain = [m.node for m in guide.path if m.node]
                    if (previous, node) not in zip(chain, chain[1:]):
                        return
                c.db.traversed(self.site, self.trail)

    @property
    def calls_in_flight(self):
        return self.decisions.calls_in_flight

    @property
    def thinking_used(self):
        return self.decisions.thinking_used

    @property
    def observations(self):
        return self.decisions.observations

    def _decision_owner(self):
        c, j = self.c, self.j
        if not c.valid(self.v) or (c.worker is not None and c.worker is not self):
            return None
        step = j.current if j and not j.done else {}
        return decision_runtime.Owner(
            mission=(self.v, self.site, self.trail.id, j),
            segment=(
                self.handoff.active,
                self.handoff.sequence,
                j.index if j else None,
                step.get("kind"),
                step.get("goal"),
            ),
            generation=c.feedback.track.generation if self.drive else None,
        )

    def _spend_call(self, name):
        if self.telemetry.calls >= 60:
            raise MissionDeferred("已到 60 次云端调用上限")
        self.telemetry.calls += 1
        if name == "review":
            self.telemetry.cloud["background"] += 1
        return self.telemetry.calls

    def _publish_call(self, request, ms, latest):
        if latest:
            self.telemetry.cloud.update(model=request["model"], effort=request["effort"], ms=ms)
        if request["tool"] != "review" and not self.c.motor:
            self.flush()

    def _decision_ports(self):
        c = self.c
        return decision_runtime.Ports(
            lock=c.lock,
            owner=self._decision_owner,
            check=self.check,
            spend=self._spend_call,
            publish=self._publish_call,
            record=self.record,
            mark=self.mark,
            invoke=decide,
            journey=lambda: self.j,
            lookup=lambda goal: c.db.store.lookup(self.site, goal),
            related=lambda target: c.db.store.related(self.site, self.trail.id, target),
        )

    def ask(self, name, context, images):
        return decision_runtime.ask(
            self._decision_ports(), self.ask_once, name, context, images
        )

    def ask_once(self, name, context, images, *, _scope=None):
        return self.decisions.once(
            self._decision_ports(), name, context, images, _scope
        )

    def note_observation(self, obs, conflict):
        with self.c.lock:
            self._decision_ports().validate()
            self.decisions.note(self.j.index, obs, conflict)

    def semantic_session(self, session):
        with self.c.lock:
            port = self._decision_ports()
            port.validate()
            return self.decisions.semantic(port, session)

    def run(self):
        try:
            self.run_mission()
        finally:
            try:
                self.close_continuation()
            finally:
                self.prefetch.close()
                self.handoff.cancel()
                self.tree.close()
                self.tools.close()
                self.route_vision.close()

    def close_continuation(self):
        leg, self.continuation = self.continuation, None
        if leg and leg.nav is not None:
            leg.nav.close()

    def run_mission(self):
        self.tools.begin(adapters.MODEL)
        normal = deferred = False
        try:
            message = self.execute()
            normal = True
        except InterruptedError:
            return
        except MissionDeferred as exc:
            deferred = True
            message = "等待恢复 · " + str(exc)[:120]
        except RuntimeError as exc:
            message = (
                str(exc)[:120] if "预览" in str(exc) else "已停止 · " + str(exc)[:120]
            )
        except Exception as exc:
            import traceback

            frame = traceback.extract_tb(exc.__traceback__)[-1]
            self.record(
                "exception",
                error=type(exc).__name__,
                file=Path(frame.filename).name,
                line=frame.lineno,
                method=frame.name,
            )
            message = "已停止，请检查相机、千问与推理服务 · " + type(exc).__name__
        finally:
            self.tools.end(normal)
        with self.c.lock:
            if self.c.valid(self.v):
                if not normal and self.drive:
                    fb = self.c.feedback
                    if (
                        link_up() is False or fb.trip != fb.track.generation
                    ) and self.c.hold_link("底盘反馈中断"):
                        return
                if (
                    (normal or deferred)
                    and self.drive
                    and self.c.authorized
                    and self.j
                    and not self.j.done
                    and (
                        self.j.current["kind"] in ("go", "return", "revisit")
                        or (deferred and self.j.current["kind"] in ("turn", "face"))
                    )
                    and not self.short_forward()
                    and self.c.worker is self
                    and not self.c.trial_only
                    and not self.c.fault
                ):
                    self.c.paused = True
                    self.j.confirmed = None
                    self.record("mission_suspended", reason=message)
                    self.checkpoint()
                    message = "进度已保留 · " + message
                self.c.finish(message)

    def execute(self):
        return mission_runtime.execute(self, different)

    def store_sightings(self, sights, ctx, pose, generation, stamp, jpeg, sample=None):
        c = self.c
        for sight in sights:
            i, x = sight["step"], sight["image_x"]
            if not any(future["step"] == i for future in ctx.get("upcoming", [])):
                continue
            self.executive.note(i, x, pose, jpeg, generation)
            if i in self.executive.ambiguous_cues:
                self.record("sighting_conflict", target_step=i, stamp=stamp, image_x=x)
                continue
            if self.drive and pose:
                ray = (
                    self.site,
                    self.trail.id,
                    i,
                    landmark_goal(self.j.steps[i]["goal"]),
                    stamp,
                    pose,
                    x,
                )
                if c.authorized:
                    self.trail.bind(generation)
                    c.db.spatial.note(*ray)
                else:
                    self.pending_rays.append((generation, ray))
            self.record(
                "sighting",
                target_step=i,
                image_x=x,
                pose=vars(pose) if pose else None,
                stamp=stamp,
                sample=sample,
            )
            self.mark(f"提前看到第 {i + 1} 段目标 · 画面横坐标 {x}/1000")

    def preparation_key(self, i, generation):
        kind = self.j.steps[i]["kind"]
        destination = self.j.start if kind == "return" else None
        if kind == "revisit":
            if i == self.j.index:
                destination = self.j.destination()
            else:
                bound = self.j.bindings.get(i)
                if bound and bound[0] == self.j.steps[i]["goal"]:
                    destination = bound[1]
        return (
            self.site,
            self.trail.id,
            self.v,
            i,
            generation,
            self.j.steps[i]["goal"],
            harness.revision(self.c.db.db, self.site),
            tuple(sorted(self.sfm_refs)),
            kind,
            destination,
        )

    def prepare_next(self, stamp, pose):
        if (
            not self.prefetch_path
            or not self.j
            or self.j.done
            or not pose
            or stamp - self.prefetch_stamp < 0.75
            or not self.c.authorized
        ):
            return
        i = self.j.index + 1
        if i < len(self.j.steps) and self.j.steps[i]["kind"] in (
            "go",
            "return",
            "revisit",
        ):
            self.prefetch_stamp = stamp
            key = self.preparation_key(i, self.c.feedback.track.generation)
            if self.prefetch.submit(key, stamp, pose, self.prefetch_path):
                self.record(
                    "preparation_requested", target_step=i, revision=key[6], stamp=stamp
                )

    def prepared_plans(self):
        with self.c.lock:
            if (
                not self.prefetch_path
                or not self.c.valid(self.v)
                or not self.c.authorized
            ):
                return
            track = self.c.feedback.track
            now = time.monotonic()
            if not track.rows or not track.ready(now):
                return
            key = self.preparation_key(self.j.index, track.generation)
            plans = self.prefetch.symbolic(key)
            self.record("skill_proposal", available=bool(plans), target_step=key[3])
            return plans

    def map_hint(self, pose, generation):
        if (
            not self.drive
            or not pose
            or self.trail.generation not in (None, generation)
            or self.j.current["kind"] != "go"
        ):
            return None
        if self.j.index in self.executive.ambiguous_cues:
            return None
        ready = None
        if (
            getattr(self, "prefetch_path", None)
            and self.c.valid(self.v)
            and self.c.authorized
        ):
            key = self.preparation_key(self.j.index, generation)
            state, ready = self.prefetch.read(key, time.monotonic(), pose)
            self.record(
                "preparation_use",
                state=state,
                target_step=key[3],
                revision=key[6],
                spatial=bool(ready and ready.get("hint")),
            )
            if ready and not ready["hint"]:
                ready = None
        self.prepared_point = ready["point"] if ready else None
        if ready:
            self.record("background_hit", revision=key[6], target_step=key[3])
        hint = (
            ready["hint"]
            if ready
            else harness.lookup(
                self.c.db.spatial,
                self.c.db.store,
                self.site,
                self.trail.id,
                self.j.index,
                self.j.current["goal"],
                pose,
            )
        )
        owner = (self.j.index, generation, self.j.current["goal"])
        if hint:
            oid = hint.get("object_id")
            if hint.get("conflict") or (
                oid
                and (
                    self.diagnostics.get("instance_conflict")
                    or self.bound_objects.get(owner, oid) != oid
                )
            ):
                self.bound_objects.pop(owner, None)
                self.diagnostics.pop("memory_id", None)
                self.prepared_point = None
                self.goal_estimate = route_memory.GoalEstimate()
                self.record(
                    "instance_conflict", reason=hint.get("conflict", "identity")
                )
                return None
            if oid:
                self.bound_objects[owner] = oid
                self.diagnostics["memory_id"] = oid
        # A nearby, contradicted bearing can also arrive from the background
        # prefetch. Keep metric estimates, discard this local direction only.
        if (
            hint
            and hint.get("source") == "local"
            and "bearing_deg" in hint
            and not hint.get("xy")
            and self.executive.look_attempts
            and self.executive.earlier_sighting(pose, generation)
        ):
            self.prepared_point = None
            hint = None
        self.goal_estimate.observe(owner, hint)
        return hint

    def registered_view(self, pose, generation, obs):
        if (
            not self.drive
            or not self.c.authorized
            or not pose
            or not self.j
            or self.j.current["kind"] != "go"
            or self.trail.generation != generation
            or obs.get("target_visible")
            or obs.get("arrival_edge")
            or self.diagnostics.get("instance_conflict")
            or self.executive.landmark.identity
            or self.executive.landmark.last_ray
        ):
            return
        goal = self.j.current["goal"]
        try:
            cached = None
            if self.prefetch_path and self.c.valid(self.v):
                k = self.preparation_key(self.j.index, generation)
                cached = self.prefetch.get(k, time.monotonic(), pose)
            if (
                cached
                and cached.get("views")
                and math.dist((pose.x, pose.y), cached["from_pose"][:2]) < 0.025
                and abs(math.remainder(pose.yaw - cached["from_pose"][2], math.tau))
                < 0.025
            ):
                candidates = cached["views"]
                self.record(
                    "background_hit", source="views", revision=k[6], target_step=k[3]
                )
            else:
                candidates = self.c.db.store.view_candidates(
                    self.site, self.trail.id, goal, pose
                )
        except (sqlite3.Error, ValueError, TypeError):
            self.record("registered_view", state="unavailable")
            candidates = []
        key = (self.j.index, generation, goal)

        def available(degrees):
            angle = max(-40, min(40, degrees))
            return self.recovery_history.unexamined(
                key, pose, angle
            ) and self.executive.can_look(pose, generation, angle)

        cue = exploration.scan_candidate(candidates, obs.get("scan_x"), available)
        if not cue:
            self.record(
                "registered_view", state="no_consensus", alternatives=len(candidates)
            )
            return
        self.record("registered_view", state="candidate", **cue)
        return cue

    def remember_axis(self, pose, generation, angle):
        self.scan_axis = (
            (self.j.index, generation, self.j.current["goal"]),
            pose,
            pose.yaw + math.radians(angle),
        )

    def survey_direction(self, pose, generation):
        scan = getattr(self.c, "scan", None)
        if (
            self.drive
            and pose
            and self.trail.generation in (None, generation)
            and self.j.current["kind"] == "go"
            and self.j.index not in self.executive.ambiguous_cues
            and self.site == SCAN_SITE
            and scan
            and self.c.authorized
        ):
            try:
                hint = self.c.db.store.survey_hint(
                    self.site, self.trail.id, self.j.current["goal"], pose, scan.rev
                )
                self.record("survey_direction", **(hint or {"source": "no_consensus"}))
                return hint
            except (ValueError, TypeError, sqlite3.Error):
                self.record("survey_direction", source="unavailable")

    def approach_view(self, pose, generation):
        key = self.j.index, generation, self.j.current["goal"]
        best = self.window.observer(key)
        if (
            best
            and pose
            and self.view_steps.get(self.j.index, 0) < 2
            and not self.closed_return()
        ):
            local = viewpoint(self.trail.points, pose, best)
            if local:
                self.record(
                    "recover_observation", observer=best, frame=local.path[-1].id
                )
                return local
        hint = self.map_hint(pose, generation)
        if (
            not hint
            or not hint.get("observer")
            or self.view_steps.get(self.j.index, 0) >= 2
        ):
            return None
        guide = viewpoint(self.trail.points, pose, hint["observer"])
        if not guide and self.sfm_refs and hint.get("source") == "aligned":
            point = getattr(
                self, "prepared_point", None
            ) or self.c.db.spatial.next_viewpoint(
                self.site, self.trail.id, pose, hint["observer"], self.sfm_refs
            )
            if point:
                key, xy = point
                guide = ViewpointGuide(
                    [Mark(-1, pose, None), Mark(key, Pose(*xy, 0), None)]
                )
        if not guide:
            return None
        # A confirmed closure overrides older traversal evidence.
        return None if self.closed_return() else guide

    def closed_return(self):
        nodes = [m.node for m in reversed(self.trail.points) if m.node]
        if not nodes:
            return False
        previous = next((n for n in nodes[1:] if n != nodes[0]), None)
        return self.c.db.spatial.closed(self.site, [nodes[0], previous])

    def park_goal(self, source):
        # Latch before awaiting inference, including across an operator pause.
        with self.c.lock:
            self.check()
            self.park_check = (self.j.index, self.c.feedback.track.generation)
            self.park_projection = None
            self.park_scale = source == "visual_growth"
            self.park_box = source in ("box_flow", "box_loss")
            if self.approach_watch and not self.approach_watch.review_only:
                self.park_watch = self.approach_watch
            else:
                self.park_watch = None
            self.local_range_stamp = None
            self.route_hit = self.approach_due = True
            self.brake()
            self.record("near_brake", source=source)
            self.mark("已接近目标，停车核对本体，不再向前试探")

    def request_target_view(self, stamp, generation, pose, ray, reason):
        with self.c.lock:
            self.check()
            self.trail.bind(self.c.feedback.track.generation)
            if (
                self.route_hit
                or not self.c.authorized
                or generation != self.trail.generation
            ):
                return False
            self.edge_view = (self.j.index, generation, pose, ray)
            self.route_hit = self.approach_due = True
            self.brake()
            self.record(
                "edge_review", stamp=stamp, ray=ray, pose=vars(pose), reason=reason
            )
            self.mark(
                "原目标接近视野边缘，停车重新观察"
                if reason == "edge"
                else "接近过程中丢失目标，停车按最后方位重新观察"
            )
            return True

    def check_growth(self, stamp, jpeg):
        self.aim_pixel = None
        if not self.watch_visual or self.route_hit:
            return False
        frame = approach_monitor.Exposure(
            self.j.index, self.c.feedback.track.generation, stamp, jpeg,
            tuple(self.approach_frames),
        )
        if not self.approach_due:
            tracker = frame.reacquire(self.track_seed, self.growth, self.box_flow)
            if tracker:
                with self.c.lock:
                    self.check()
                    if frame[:2] != (self.j.index, self.c.feedback.track.generation):
                        return False
                    self.window.interrupt()
                    self.monitor.visual = harness.VisualRange()
                    self.monitor.rows.clear()
                    self.monitor.repeats = 0
                    self.growth = tracker
                    self.growth_origin = frame.pose()
                    self.box_flow = None
                    self.record(
                        "growth_reacquired",
                        stamp=stamp,
                        seed=tracker.seed,
                        origin=vars(self.growth_origin),
                    )
        if self.edge_watch and self.sent:
            with self.c.lock:
                self.check()
                track = self.c.feedback.track
                generation = track.generation
                self.trail.bind(generation)
                pose = paired_pose(track, stamp)
            ray = self.edge_watch.update(stamp, jpeg, pose)
            if ray is not None:
                return self.request_target_view(stamp, generation, pose, ray, "edge")
        if self.route_hit or not (self.growth or self.box_flow):
            return False
        cue = frame._replace(generation=self.trail.generation).update(
            self.growth,
            self.box_flow,
            self.growth_origin,
            self.approach_watch,
            sent=self.sent,
            checked=self.j.index in self.approach_checks,
            record=self.record,
        )
        self.aim_pixel = cue.aim
        if cue.lost:
            return self.request_target_view(stamp, self.trail.generation, *cue.lost, "lost")
        if not cue.source:
            return False
        with self.c.lock:
            self.check()
            if self.route_hit:
                return True
            if cue.source == "reframe":
                track = self.c.feedback.track
                pose = paired_pose(track, stamp)
                if pose and track.generation == self.trail.generation:
                    x = round(self.growth.last[0] / 0.384)
                    self.record(
                        "edge_reframe", stamp=stamp, x=x, component=self.growth.last
                    )
                    return self.request_target_view(
                        stamp, track.generation, pose, bearing(pose, x), "edge"
                    )
                self.brake()
                self.route_hit = self.approach_due = True
                self.record("edge_unpaired", stamp=stamp)
                return True
            self.park_goal(cue.source)
            approach_monitor.log_expansion(
                stamp, cue.source, self.growth, self.box_flow, self.record
            )
        return True

    def prepare_approach(self, obs):
        self.edge_watch = self.edge_view = None
        self.window.interrupt()
        self.track_seed = None
        self.growth = None
        self.growth_origin = None
        self.pending_approach = None
        self.box_flow = self.aim_pixel = None
        self.approach_watch = None
        self.approach_due = False
        if not (
            self.drive
            and self.visual_leg
            and not self.trail.active
            and self.j.current["kind"] == "go"
            and self.hint_pose
            and not self.short_forward()
            and approach_monitor.eligible(obs)
        ):
            return
        with self.c.lock:
            self.check()
            generation = self.c.feedback.track.generation
            target = approach_monitor.Target(
                self.j.index, generation, self.j.current["goal"]
            )
            if not self.c.authorized:
                # The first skill opens LightNav before the operator confirms.
                # Defer the same observation, never a prediction or a command.
                self.pending_approach = target.defer(self.reference, obs)
                return
            if self.trail.generation not in (None, generation):
                return
            self.trail.bind(generation)
            identity = self.executive.landmark.identity
            checked = target.step in self.approach_checks
            self.approach_watch = target.watch(
                self.c.db.db,
                self.site,
                self.hint_pose,
                obs,
                self.pivot_maps | self.direct_maps,
                self.goal_estimate,
                checked=checked,
                identity=identity,
            )
            if self.approach_watch:
                self.record(
                    "approach_watch",
                    final_budget=self.approach_watch.final_budget,
                    xy=self.approach_watch.xy,
                    origin=vars(self.hint_pose),
                    review_only=self.approach_watch.review_only,
                )

        if self.reference and identity:
            # Use exactly the seed kept for replay. A pre-confirmation observation
            # has no archive yet. Retain its thumbnail only after authorization.
            seed = self.reference
            if self.observation_pose and self.observation_pose[1:] == (
                self.hint_pose,
                generation,
            ):
                stamp = self.observation_pose[0]
                if self.observation_rgb and self.observation_rgb[0] == stamp:
                    seed = self.observation_rgb[1]
                else:
                    seed = archive_thumb(self.reference)
                    with self.c.lock:
                        self.check()
                        self.journal.image(stamp, seed)
            tracks = target.start(
                self.hint_pose, obs, seed, allow_edge=not self.approach_watch and not checked
            )
            self.track_seed, self.growth, self.box_flow, self.edge_watch, self.growth_origin = tracks
            tracks.describe(self.hint_pose, self.record)

    def observe_approach(self):
        # A geometry cue only creates an observation boundary. No acceptance
        # or change of target, and no continuation of the old predictions.
        if not (self.continuation and self.continuation.stop_only):
            self.close_continuation()
        self.await_stop()
        stamp, image = self.frame_after(self.frame()[0])
        with self.c.lock:
            self.check()
            self.approach_checks.add(self.j.index)
            watch, self.approach_watch = self.approach_watch, None
            edge, self.edge_view = self.edge_view, None
            track = self.c.feedback.track
            self.trail.bind(track.generation)
            pose = paired_pose(track, stamp)
            angle = 0
            if not self.parked_goal():
                if not self.c.authorized or not pose:
                    return
                angle = approach_monitor.review_turn(
                    (self.j.index, track.generation), pose, edge, watch,
                    lambda: track.view(time.monotonic())["still"],
                    self.record,
                )
                if angle is None:
                    return
            self.j.confirmed = None
            self.reference = image
            self.hint_pose = pose
        if angle:
            self.mark("转向观察原目标")
            self.tools.call("turn_relative", angle)

    def route_failure(self):
        guide = self.trail.active
        if not (self.drive and guide and self.grid and self.grid_step == self.j.index):
            return False
        if self.grid_deviation or (isinstance(guide, HomeGuide) and guide.replan):
            return True
        with self.c.lock:
            track = self.c.feedback.track
            if not self.stops or not track.rows or self.route_hit:
                self.route_miss = None
                return False
            pose = Pose.from_row(track.rows[-1])
            previous = self.route_miss
            if previous and previous[0] == self.stops:
                return False
            self.route_miss = (self.stops, pose)
            return bool(
                previous
                and previous[0] + 1 == self.stops
                and previous[1].distance(pose) < 0.25
                and pose.distance(guide.path[-1].pose) > 1.2
            )

    def replan_route(self, stamp, reason):
        """Exclude only this failed approach. Never change the parent step."""
        self.await_stop()
        fresh, _ = self.frame_after(stamp)
        with self.c.lock:
            self.check()
            track = self.c.feedback.track
            guide = self.trail.active
            pose = paired_pose(track, fresh)
            if (
                not self.c.authorized
                or not pose
                or not guide
                or self.trail.generation != track.generation
                or self.grid_step != self.j.index
            ):
                return False
            end = guide.path[-1]
            if pose.distance(end.pose) <= 1.0 and not self.grid_deviation:
                return False
            # A turn in place is not evidence of a blocked connection.
            # First update the measured heading; allow one attempt per edge.
            edge = (self.j.index, path_id(guide), guide.path[guide.target].id)
            homing = isinstance(guide, HomeGuide)
            blocked = homing and self.grid.home_obstructed(pose, end.pose)
            retarget = (
                homing
                and guide.replan
                and not blocked
                and guide.path[0].pose.distance(end.pose) - guide.best >= 1.0
                and abs(guide.hint(pose)["turn_deg"]) >= 35
            )
            if (
                (retarget or (self.rotated and not (homing and guide.replan)))
                and not blocked
                and not self.grid_deviation
                and not self.exit_conflict
                and edge not in self.reoriented
                and self.route_attempts < 3
                and guide.on_current_edge(pose)
                and not self.c.db.spatial.closed(self.site, [self.here, *guide.nodes()])
            ):
                self.reoriented.add(edge)
                self.route_attempts += 1
                self.rotated = self.route_hit = False
                self.stops = guide.turns = self.executive.alignments = 0
                if homing:
                    guide.replan = False
                    guide.last_instruction = guide.last_progress = pose
                    guide.best = pose.distance(end.pose)
                self.close_continuation()
                self.route_miss = None
                self.j.confirmed = self.telemetry.guidance = self.hint = None
                self.record(
                    "route_reorient",
                    retarget_home=retarget,
                    frame=edge[2],
                    pose=vars(pose),
                    attempt=self.route_attempts,
                )
                self.mark(
                    "返程已偏离目标方向，按当前位置重新对准起点"
                    if retarget
                    else "原地转向未前进，先更新航向，保留通路"
                )
                return NEW_VIEW
            self.route_attempts += 1
            self.project_survey(pose)
            target = guide.lookahead(pose, 0.75)
            angle = math.atan2(target.y - pose.y, target.x - pose.x)
            excluded = (
                pose.x + 0.65 * math.cos(angle),
                pose.y + 0.65 * math.sin(angle),
            )
            if (
                homing
                and (guide.replan or self.rotated or blocked)
                and not self.exit_conflict
            ):
                # Divergence is not proof that the route toward HOME is blocked.
                # Keep the measured way back open and plan from the latest pose.
                excluded = None
                self.grid.rejoin(track.route_tail, pose)
            elif self.grid_deviation:
                excluded = None
                trace, self.departure_trace = self.departure_trace, None
                rows = list(track.rows)
                if (
                    trace
                    and trace[0] == track.generation
                    and trace[1] is self.grid
                    and rows
                ):
                    # Keep the actual departure plus any samples evicted while stopping.
                    # Costmap.rejoin still rejects gaps, jumps, and excluded cells.
                    prior = trace[2]
                    bridge = [
                        p
                        for p in track.route_tail
                        if prior[-1]["t"] < p["t"] < rows[0]["t"]
                    ]
                    rows = [p for p in prior if p["t"] < rows[0]["t"]] + bridge + rows
                joined = self.grid.rejoin(rows, pose)
                self.record(
                    "grid_rejoin",
                    joined=bool(joined),
                    samples=len(rows),
                    pose=vars(pose),
                )
            elif self.rotated and not self.exit_conflict:
                # A second pivot still isn't evidence of an obstacle ahead.
                excluded = None
                self.grid.rejoin(track.route_tail, pose)
            else:
                self.grid.exclude(excluded)
            candidate = None
            if self.route_attempts <= 3 and not self.c.db.spatial.closed(
                self.site, [self.here, *guide.nodes()]
            ):
                candidate = GridGuide.make(
                    self.grid, Mark(-1000, pose, None), end, guide.refine_goal
                )
            self.record(
                "grid_replan",
                reason=reason,
                attempt=self.route_attempts,
                excluded=excluded,
                points=[[m.pose.x, m.pose.y] for m in candidate.path]
                if candidate
                else [],
            )
            self.executive.replan = dict(
                reason=reason,
                action="按当前位置重选已知通路"
                if isinstance(guide, HomeGuide) and guide.replan
                else "沿实走轨迹接回"
                if self.grid_deviation
                else "排除受阻方向后换路",
                result="已重规划" if candidate else "无可用替代路径",
            )
            self.route_exhausted = not candidate
            if not candidate:
                self.mark("未找到新的已知通路")
                return False
            self.trail.active = candidate
            self.survey_plan(candidate)
            self.route_miss = None
            self.route_hit = self.grid_deviation = False
            self.j.confirmed = self.hint = self.telemetry.guidance = None
            self.stops = self.executive.alignments = 0
            self.block_candidate = None
            self.mark(f"已换路 · 第 {self.route_attempts} 次局部重规划，保留原目标")
        self.close_continuation()
        return NEW_VIEW

    def recover_plan(self, obs, stamp, jpeg, reason):
        if (
            self.drive
            and self.grid
            and self.trail.active
            and self.grid_step == self.j.index
            and self.j.current["kind"] in ("return", "revisit")
            and not retrace(self.route_text())
            and (not obs or obs.get("action") == "blocked")
        ):
            return self.replan_route(stamp, reason)
        # Retry only after a confirmed standstill, with a newer exposure. If a
        # skill partly moved, discard the old scene and relocalize the parent.
        for _ in range(3):
            self.last_recovery = None
            update = self.replan(obs, stamp, jpeg, reason)
            if not self.last_recovery or not update:
                return update
            origin, generation, detail = self.last_recovery
            self.await_stop()
            sample = self.tools.take_snapshot()
            failure = self.recovery_history.failed_at()
            boundary = max(stamp, failure) if failure is not None else stamp
            fresh, image = (
                sample if sample and sample[0] > boundary else self.frame_after(boundary)
            )
            with self.c.lock:
                self.check()
                track = self.c.feedback.track
                p = paired_pose(track, fresh)
                if not self.c.authorized or generation != track.generation or not p:
                    return False
                if (
                    p.distance(origin) > 0.10
                    or abs(math.remainder(p.yaw - origin.yaw, math.tau)) > 0.09
                    or different(jpeg, image)
                ):
                    return update
                self.observation_pose = (fresh, p, generation)
                # No new semantic observation is needed to score a failed
                # manoeuvre that changed neither pose nor view. Consume it
                # before the next strategy can replace the pending outcome.
                if failure is not None:
                    key = (self.j.index, generation, self.j.current["goal"])
                    observation_runtime.record_recovery_effect(self, key, p, fresh, False)
                self.record("replan_retry", cause=detail)
            reason = detail
            stamp, jpeg = fresh, image
        return False

    def replan(self, obs, stamp, jpeg, reason):
        """Insert a temporary skill. Never advance the user goal on recovery."""
        c, ex = self.c, self.executive
        with c.lock:
            self.check()
            planning_started = time.monotonic()
            if (
                not self.drive
                or not c.authorized
                or self.j.current["kind"] != "go"
                or self.trail.active
                or self.short_forward()
                or self.turn
                or (
                    self.j.index > 0
                    and self.j.steps[self.j.index - 1]["kind"] == "turn"
                    and obs.get("target_visible")
                    and not ex.translation_requested
                    and obs.get("action") == "ambiguous"
                )
                or not c.feedback.track.rows
            ):
                return False
            generation = c.feedback.track.generation
            pose = self.boundary_pose(stamp, generation)
            if not pose or self.trail.generation not in (None, generation):
                return False
            history_key = (self.j.index, generation, self.j.current["goal"])
            decision = choose_recovery(self, obs, stamp, pose, history_key, reason)
            if decision is None:
                return False
            strategy = decision.strategy
            self.location_candidate = self.j.confirmed = ex.pending_aim = None
            ex.landmark.independent = False
            ex.state = "停车重规划"
            now = time.monotonic()
            self.record(
                "recovery_timing",
                strategy=strategy,
                lock_ms=round((now - planning_started) * 1000, 2),
                beat_age_ms=round((now - c.last_beat) * 1000) if c.last_beat else None,
            )
            self.mark(ex.state + " · " + reason)
        self.close_continuation()
        self.await_stop()
        t, image = self.frame_after(stamp)
        if different(jpeg, image):
            return NEW_VIEW
        recovery = Recovery(
            self,
            generation,
            pose,
            reason,
            scan_yaw=decision.baseline,
            look_at=decision.look_at,
        )
        self.sample_image(t, image, "vlnce")
        now = recovery.current()
        if (
            not now
            or now.distance(pose) > 0.10
            or abs(math.remainder(now.yaw - pose.yaw, math.tau)) > math.radians(5)
            or strategy not in decision.options
        ):
            return False
        with c.lock:
            self.check()
            recovery_token = self.bind_step()
            self.replans.append((self.j.index, pose, strategy))
            if strategy.startswith("scan_"):
                self.record(
                    "search_choice",
                    source=decision.source,
                    degrees=decision.degrees,
                    strategy=strategy,
                )
            ex.retries["重规划"] += 1
            ex.replan = dict(
                reason=reason,
                action=LABELS[strategy],
                result="进行中",
                attempt=decision.attempt,
            )
            self.record(
                "replan",
                goal=self.j.current["goal"],
                strategy=strategy,
                reason=reason,
                options=decision.options,
            )
        success = False
        try:
            success = self.tree.execute(
                self.j.index,
                lambda name: self.tools.call(name, recovery, decision.guide),
            )
            if success and decision.source == "registered_view":
                with c.lock:
                    self.check()
                    if generation == c.feedback.track.generation and c.authorized:
                        if decision.hint.get("observations", 0) >= 2:
                            self.remember_axis(
                                pose, generation, decision.hint["bearing_deg"]
                            )
                        self.record("registered_view", state="used", **decision.hint)
            if success and strategy == "restart_leg":
                with c.lock:
                    self.check()
                    self.stops = 0
                    self.memory.clear()
                    self.mark("已回到本段起点附近 · 重新观察原目标，不跳过任务")
        finally:
            with c.lock:
                status = "已执行，重新观察" if success else "未完成，保留原目标"
                detail = recovery.failure
                if detail:
                    status += " · " + detail
                    self.last_recovery = (pose, generation, detail)
                ex.replan["result"] = status
                after = recovery.current() if c.valid(self.v) else None
                outcome = dict(
                    strategy=strategy,
                    result=status,
                    success=success,
                    moved_m=round(pose.distance(after), 2) if after else None,
                    turn_deg=round(
                        math.degrees(math.remainder(after.yaw - pose.yaw, math.tau))
                    )
                    if after
                    else None,
                )
                self.outcomes.append((recovery_token, outcome))
                self.record("replan_result", **outcome)
                if after and c.feedback.track.generation == generation:
                    self.recovery_history.begin(
                        history_key,
                        pose,
                        strategy,
                        self.clock.monotonic(),
                        obs.get("target_visible"),
                        executed=bool(success and not detail),
                    )
                if c.valid(self.v):
                    self.mark("重规划 · " + LABELS[strategy] + " · " + status)
        # Even a partial pivot invalidates the original view.
        return (
            NEW_VIEW
            + "刚才的恢复方式为"
            + LABELS[strategy]
            + "，"
            + status
            + "。不得重复受阻动作。"
        )

    def recover_view(self, obs, stamp, jpeg):
        updated = self.look_from_memory(obs, stamp, jpeg)
        if (
            updated
            or obs.get("target_visible")
            or obs["action"] not in ("help", "ambiguous", "navigate")
        ):
            return updated
        c = self.c
        with c.lock:
            self.check()
            if (
                not self.drive
                or not c.authorized
                or self.j.current["kind"] != "go"
                or self.trail.active
                or self.short_forward()
            ):
                return False
            generation = c.feedback.track.generation
            if self.trail.generation != generation:
                return False
            pose = self.boundary_pose(stamp, generation)
            guide = self.approach_view(pose, generation)
            if not guide:
                return False
        result = self.tools.call("move_to_view", guide, pose, generation, stamp, jpeg)
        # A partial approach invalidates the old view. Never drive again on it.
        if result == "flank_review":
            self.inspect_flank()
        return (
            NEW_VIEW
            if task_graph.interrupted(result) and result is not False
            else result
        )

    def move_to_view(self, guide, pose, generation, stamp, jpeg):
        c = self.c
        with c.lock:
            self.check()
            target = guide.path[-1].pose
            angle = round(
                math.degrees(
                    math.remainder(
                        math.atan2(target.y - pose.y, target.x - pose.x) - pose.yaw,
                        math.tau,
                    )
                )
            )
            if abs(angle) > 15 or self.executive.exit_issue(
                dict(action="navigate", semantic=True, aim_x=500 - angle * 10),
                pose,
                generation,
            ):
                return False
        fresh_stamp, fresh = self.frame_after(stamp)
        if different(jpeg, fresh):
            return False
        ctx = dict(bearing_deg=angle, distance_m=round(pose.distance(target), 2))
        self.record("viewpoint_plan", frame=guide.path[-1].id, **ctx)
        latest, image = self.frame_after(fresh_stamp)
        if different(fresh, image):
            return False
        with c.lock:
            self.check()
            track = c.feedback.track
            now = paired_pose(track, latest)
            if (
                not now
                or not c.authorized
                or generation != track.generation
                or not track.rows
                or any(
                    pose.distance(p) > 0.1
                    or abs(math.remainder(p.yaw - pose.yaw, math.tau)) > math.radians(5)
                    for p in (now, Pose.from_row(track.rows[-1]))
                )
            ):
                return False
            self.view_steps[self.j.index] = self.view_steps.get(self.j.index, 0) + 1
            self.reference = image
            self.location_candidate = self.j.confirmed = self.executive.pending_aim = (
                None
            )
            self.executive.landmark.independent = False
            self.executive.state = "地图接近观察位"
            self.mark("地图引导至已走过的观察位 · 停车后重新找目标")
            self.trail.active = guide
            self.hint = guide.hint(now)
            self.telemetry.guidance = deepcopy(self.hint)
            self.hint_pose = now
        try:
            self.close_continuation()
            result = self.segment(
                "vlnce",
                "Move a short distance toward the nearby open floor ahead and stop.",
            )
            if task_graph.interrupted(result):
                return result if result is not False else "recheck_course"
        finally:
            with c.lock:
                self.trail.active = self.hint = None
                if c.valid(self.v):
                    self.telemetry.guidance = None
            self.close_continuation()
        return NEW_VIEW

    def boundary_pose(self, stamp, generation):
        if (
            self.observation_pose
            and self.observation_pose[0] == stamp
            and self.observation_pose[2] == generation
        ):
            return self.observation_pose[1]
        return paired_pose(self.c.feedback.track, stamp)

    def look_direction(self, pose, generation):
        ex = self.executive
        alternate = ex.alternate_view(pose, generation)
        if alternate:
            return alternate
        local = ex.look_direction(pose, generation)
        if local and local[1] == "lock":
            return local
        # A directional request refers to the departure pose. A single sighting
        # has no depth and must not rewind an observation just made from here.
        sector = None
        if (
            pose
            and ex.departure
            and ex.exit_landmark
            and self.j
            and not ex.landmark.last_ray
            and not ex.translation_requested
            and not ex.look_attempts
            and self.j.current["kind"] == "go"
        ):
            start, epoch = ex.departure
            offset = intent.search_sector(self.j.current["goal"])
            if offset and epoch == generation and pose.distance(start) < 0.35:
                turn = round(
                    math.degrees(math.remainder(start.yaw - pose.yaw, math.tau))
                )
                sector = offset + turn
                if abs(sector) > abs(offset) + 10 or sector * offset <= 0:
                    sector = None
                if local and local[1] == "sighting" and local[0] * offset < 0:
                    local = None
        if local and local[1] == "sighting" and self.j and self.replans:
            key = (self.j.index, generation, self.j.current["goal"])
            if any(
                i == self.j.index
                and p.distance(pose) < 0.45
                and name.startswith("scan_")
                for i, p, name in self.replans
            ) and not self.recovery_history.novel(
                key, pose, pose.yaw + math.radians(local[0])
            ):
                local = None
        if local:
            return local
        hint = self.map_hint(pose, generation)
        if hint and abs(hint.get("bearing_deg", 0)) >= 10:
            return max(-40, min(40, hint["bearing_deg"])), "map"
        # A single old line of sight gives no range. After a progress
        # stop, try its heading once if the robot is still on that ray.
        # Only select a camera angle, never infer arrival or traversability.
        ex = self.executive
        if (
            pose
            and self.rotated
            and ex.retries["停车观察"]
            and not ex.look_attempts
            and ex.landmark.last_ray
            and not (hint and "bearing_deg" in hint)
        ):
            old, angle, epoch = ex.landmark.last_ray
            dx, dy = pose.x - old.x, pose.y - old.y
            along = dx * math.cos(angle) + dy * math.sin(angle)
            lateral = dy * math.cos(angle) - dx * math.sin(angle)
            delta = round(math.degrees(math.remainder(angle - pose.yaw, math.tau)))
            if (
                epoch == generation
                and along > 0.65
                and abs(lateral) < 0.55
                and 10 <= abs(delta) <= 80
            ):
                return max(-40, min(40, delta)), "approach"
        if not hint or "bearing_deg" not in hint:
            handoff = ex.handoff_view(pose, generation)
            if handoff:
                return handoff
            if sector and abs(sector) >= 10:
                return sector, "instruction"
        if (
            self.j
            and not sector
            and not ex.landmark.identity
            and not (hint or {}).get("xy")
            and not self.diagnostics.get("instance_conflict")
        ):
            cue = self.survey_direction(pose, generation)
            if cue and abs(cue["bearing_deg"]) >= 10:
                angle = max(-40, min(40, cue["bearing_deg"]))
                key = (self.j.index, generation, self.j.current["goal"])
                if self.recovery_history.novel(
                    key, pose, pose.yaw + math.radians(angle)
                ):
                    return angle, "survey_view"
        if hint and "bearing_deg" not in hint:
            guide = self.approach_view(pose, generation)
            if guide:
                target = guide.path[-1].pose
                delta = math.remainder(
                    math.atan2(target.y - pose.y, target.x - pose.x) - pose.yaw,
                    math.tau,
                )
                angle = round(math.degrees(delta))
                if abs(angle) > 15:
                    return max(-90, min(90, angle)), "viewpoint"

    def observation_turn(self, pose, generation, obs):
        ex = self.executive
        if not ex.can_look(pose, generation):
            return
        ex.look_attempts = len(ex.looks_at(pose, generation))
        preferred = self.look_direction(pose, generation)
        if preferred and ex.can_look(pose, generation, preferred[0]):
            return (*preferred, 0)
        cue = self.registered_view(pose, generation, obs)
        if cue and 10 <= abs(cue["bearing_deg"]) <= 40:
            return cue["bearing_deg"], cue["source"], cue.get("observations", 0)
        if (
            pose
            and self.trail.generation == generation
            and self.executive.mode == "Explore"
            and not self.executive.landmark.identity
            and not self.executive.landmark.last_ray
            and not self.diagnostics.get("instance_conflict")
            and obs.get("action") == "navigate"
            and obs.get("target_visible") is False
            and not obs.get("branches")
            and not obs.get("arrival_edge")
            and not obs.get("scan_x")
            and not cue
        ):
            angle = self.executive.branches.resume_angle(pose)
            if angle is not None and abs(angle) >= 12:
                # A reverse approach often ends facing the wrong way. Take one
                # bounded look, then reason from the new view before proceeding.
                return max(-60, min(60, angle)), "fork_view", 0

    def look_from_memory(self, obs, stamp, jpeg):
        """Resolve an occluded landmark without turning an old sighting into a drive command."""
        c, ex = self.c, self.executive
        with c.lock:
            self.check()
            if (
                not self.drive
                or not c.authorized
                or self.j.current["kind"] != "go"
                or self.trail.active
                or self.short_forward()
            ):
                return False
            generation = c.feedback.track.generation
            pose = self.boundary_pose(stamp, generation)
            candidate = self.observation_turn(pose, generation, obs)
            if (
                candidate
                and candidate[1] == "survey_view"
                and obs.get("target_visible")
            ):
                return False
            if not candidate or not ex.can_look(pose, generation, candidate[0]):
                return False
            angle, source, support = candidate
        fresh_stamp, fresh = self.frame_after(stamp)
        if different(jpeg, fresh):
            return False
        with c.lock:
            self.check()
            now_pose = paired_pose(c.feedback.track, fresh_stamp)
            if not pose or not now_pose:
                return False
            latest = self.observation_turn(now_pose, generation, obs)
            if (
                abs(math.remainder(pose.yaw - now_pose.yaw, math.tau)) > math.radians(5)
                or c.feedback.track.generation != generation
                or not latest
                or latest[1] != source
                or abs(latest[0] - angle) > 2
                or pose.distance(now_pose) > 0.10
            ):
                return False
            self.location_candidate = self.j.confirmed = ex.pending_aim = None
            ex.landmark.independent = False
            ex.state = "主动观察"
            self.hint_pose = now_pose
            self.reference = fresh
            self.telemetry.pred = None
            side = "右" if angle < 0 else "左"
            self.record("look_plan", source=source, degrees=angle, stamp=fresh_stamp)
            basis = "指令" if source == "instruction" else "记忆"
            self.mark(f"本机规划 · 按{basis}原地向{side}转约 {abs(angle)}° 观察")
        self.close_continuation()
        with c.lock:
            self.check()
            if generation != c.feedback.track.generation or not c.authorized:
                return False
        if not self.tools.call("turn_relative", angle):
            return "转向未执行，丢弃旧观测，按现场重新定位"
        with c.lock:
            self.check()
            if generation != c.feedback.track.generation or not c.authorized:
                return NEW_VIEW
            ex.record_look(now_pose, generation, angle)
            if source == "registered_view":
                support = min(support, latest[2])
                self.record(
                    "registered_view",
                    state="used",
                    source=source,
                    bearing_deg=angle,
                    observations=support,
                )
                if support >= 2:
                    self.remember_axis(now_pose, generation, angle)
            if (
                not ex.inspection_start
                or ex.inspection_start[0].distance(now_pose) > 0.25
            ):
                ex.inspection_start = (now_pose, generation)
            if (
                source == "earlier_sighting"
                and generation == c.feedback.track.generation
            ):
                ex.restore_sighting(now_pose, generation)
            self.record(
                "look_turn",
                source=source,
                degrees=angle,
                position=vars(now_pose).copy(),
                attempt_at_view=ex.look_attempts,
            )
            self.mark(f"已按{basis}转向观察 · 停稳重新定位当前目标")
        return NEW_VIEW

    def wait_for_scene(self, jpeg, reason, *, visible=None):
        """Last recovery branch. Do not poll a static scene for external changes."""
        c, ex = self.c, self.executive
        if not self.drive:
            return None
        self.close_continuation()
        self.await_stop()
        with c.lock:
            self.check()
            self.j.confirmed = self.location_candidate = ex.pending_aim = None
            ex.landmark.independent = False
            self.telemetry.pred = None
            if c.authorized and c.motor:
                self.checkpoint()
            track = c.feedback.track
            generation = track.generation
            key = (self.j.index, generation, self.j.current["goal"])
            options = []
            if (
                c.authorized
                and c.motor
                and track.rows
                and self.trail.generation == generation
                and not self.parked_goal()
                and not ex.landmark.arrival_ray
                and self.extra_views.get(self.j.index, 0) < 2
                and track.view(time.monotonic())["still"]
            ):
                pose = Pose.from_row(track.rows[-1])
                history = self.recovery_history
                history.seen(key, pose)
                choices = [
                    s
                    for s, d in (("scan_left", 35), ("scan_right", -35))
                    if history.novel(key, pose, pose.yaw + math.radians(d))
                ]
                options = history.rank(key, pose, pose.yaw, choices)
        if options:
            name = self.tree.choose(self.j.index, recovery=options, allowed=options)
            if name in options:
                self.extra_views[self.j.index] = (
                    self.extra_views.get(self.j.index, 0) + 1
                )
                recovery = Recovery(self, generation, pose, reason)
                self.record("active_observation", reason=reason, strategy=name)
                ok = self.tree.execute(
                    self.j.index, lambda skill: self.tools.call(skill, recovery, None)
                )
                with c.lock:
                    self.check()
                    history.begin(
                        key, pose, name, self.clock.monotonic(), visible,
                        executed=bool(ok), source="active_observation",
                    )
                    if ok:
                        ex.alignments = self.stops = 0
                        self.block_candidate = None
                        self.memory.clear()
                        self.mark("已主动换视角 · 继续定位当前目标")
                        return NEW_VIEW
        with c.lock:
            self.check()
            ex.state = "已保留任务进度"
            c.paused_run, c.paused = ResumePoint.capture(self), True
            self.record("recovery_exhausted", reason=reason)
            return None

    def recover_fork(self, obs, resolution):
        """Revisit an actual fork after repeated blind detours, not on a single failed look."""
        ex = self.executive
        book = ex.branches
        if (
            not resolution
            or resolution["status"] != "searching"
            or resolution["missed_sectors"] < 2
            or self.j.current["kind"] != "go"
            or self.j.current.get("native_instruction")
            or self.short_forward()
            or self.trail.active
            or self.j.confirmed
            or not ex.previous
            or book.returning
            or book.recoveries >= 4
            or ex.mode != "Explore"
            or ex.landmark.identity
            or obs.get("target_visible")
            or obs.get("branches")
            or obs.get("arrival_edge")
            or obs.get("scan_x")
            or obs.get("action") != "navigate"
            or self.exit_conflict
        ):
            return False
        fork = book.fallback(self.trail.points, ex.previous)
        return bool(fork and self.return_to_fork(fork, "unproductive_search"))

    def return_to_fork(self, fork, reason):
        c, ex = self.c, self.executive
        with c.lock:
            self.check()
            if (
                not self.drive
                or not c.authorized
                or not fork.node
                or self.trail.generation not in (None, c.feedback.track.generation)
                or self.trail.active
                or fork not in self.trail.points
                or not ex.previous
            ):
                return False
            self.remember(*self.frame(), reason)
            path = self.trail.points[self.trail.points.index(fork) :][::-1]
            if not continuous_return(
                self, path, ex.previous, c.feedback.track.generation, 0.35
            ):
                return False
            ex.branches.recoveries += 1
            ex.branches.returning = fork
            self.trail.guide_index = self.j.index
            self.trail.active = Guide(path)
            self.handoff.missed_sectors = 0
            self.stops = 0
            self.sent = False
            self.j.confirmed = self.waiting_fork = None
            self.memory.clear()
            self.record("backtrack", node=fork.node, frame=fork.id, reason=reason)
            self.mark(f"重新规划至有未搜索方向的路口 {fork.node}")
            return True

    def save_fork(self, stamp, jpeg):
        if self.waiting_fork and self.drive and self.c.authorized:
            node, pose, xs = self.waiting_fork
            self.waiting_fork = None
            track = self.c.feedback.track
            current = paired_pose(track, stamp)
            if (
                not current
                or current.distance(pose) >= 0.25
                or self.trail.generation not in (None, track.generation)
            ):
                return
            # A rotation may clear the motion flag while the last named place
            # remains metres away. Never attach its photo to a different fork.
            nearby = self.executive.branches.nearby(current)
            if nearby and nearby.mark in self.trail.points:
                node = nearby.mark.node
            else:
                anchor = next(
                    (
                        p.pose
                        for p in reversed(self.trail.points)
                        if p.node == node and node
                    ),
                    None,
                )
                if node is None or (anchor and anchor.distance(current) > 0.75):
                    node = self.c.db.save(self.site, "探索路口", jpeg)
                    self.record(
                        "fork_created",
                        node=node,
                        previous=self.here,
                        pose=vars(current),
                    )
            self.telemetry.current = self.here = node
            self.remember(stamp, jpeg, "branch", node)
            if not self.trail.points:
                return
            last = self.trail.points[-1]
            if last.node == node and last.pose.distance(pose) < 0.25:
                self.executive.branches.observe(last, xs, pose)
                self.record("branch", node=node, frame=last.id, directions=xs)

    def _heading(self):
        return turn_runtime.Heading.for_step(self.site, self.trail, self.c.db, self.j)

    def initial_delta(self, yaw, generation):
        return self._heading().initial_delta(yaw, generation)

    def facing_target(self, pose, generation):
        return self._heading().facing_target(pose, generation, self.record)

    face_delta = staticmethod(turn_runtime.face_delta)

    def execute_turn(self, alignment=None):
        self.close_continuation()
        c, j = self.c, self.j
        self.await_stop()
        goal = (
            j.current["goal"]
            if alignment is None
            else f"对准通路原地{'左' if alignment > 0 else '右'}转 {abs(alignment)}°"
        )
        with c.lock:
            self.check()
            self.telemetry.local, self.telemetry.pred = goal, None
        self.wait_authorization()
        stamp, before = self.frame()
        spin = turn_runtime.Spin(
            lock=c.lock,
            check=self.check,
            guard=c.feedback.guard,
            track=lambda: c.feedback.track,
            frame=self.frame,
            emit=self.emit,
            brake=self.brake,
            mark=self.mark,
            record=self.record,
            different=different,
            initial_delta=self.initial_delta,
            facing_target=self.facing_target,
        )
        with c.lock:
            plan = spin.prepare(
                j.current, j.start, alignment, self.turn, before, self.reference, self.hint_pose
            )
            if plan is None:
                return
            self.turn = plan.turn
            if not j.start and len(j.steps) > 1:
                j.start = self.here = self.telemetry.current = c.db.save(
                    self.site, "转向前起点", before
                )
            self.remember(
                stamp, before, "corner", self.here if alignment is None else None
            )
            self.save_fork(stamp, before)
            self.mark(goal + " · 仅角速度")
        spin.rotate(plan)
        self.await_stop()
        with c.lock:
            actual = spin.verify(plan)
            self.turn = None
            self.sent = False
            self.stops = 0
            self.memory.clear()
            self.reference = None
            j.confirmed = None
            self.remember(*self.frame(), "turn")
            if alignment is None:
                self.record("orientation_verified", actual=actual)
                j.index += 1
                self.telemetry.index = j.index
                self.checkpoint()
            self.mark("转向完成并停稳 · " + goal)
            return True

    def short_forward(self):
        return bool(
            len(self.j.steps) == 1
            and not self.j.current.get("native_instruction")
            and self.j.current["kind"] == "go"
            and (
                re.fullmatch(
                    r"(?:请)?(?:前往|直行|向前走?|往前走?|前进|直走)(?:一小段|一段|几步|一点|短距离)(?:距离)?[。！!]?",
                    self.text.strip(),
                )
                or (
                    re.search(
                        r"(直行|向前|往前|前进|直走).{0,8}(一小段|一段|几步|一点|短距离)",
                        self.text,
                    )
                    and re.search(r"停(下|住|车|止)", self.text)
                )
            )
        )

    check_stalled_endpoint = endpoint_policy.check_stalled_endpoint
    tracked_stamps = endpoint_policy.tracked_stamps
    endpoint_candidate = endpoint_policy.endpoint_candidate

    def stable_arrival(self, obs, stamp, pose, generation, support):
        """Bind a second view to this stop only, without merging historical nodes."""
        lock = self.executive.landmark
        if (
            not self.j.confirmed
            or not lock.last_ray
            or not lock.last_view
            or not pose
            or self.picture_ids
            or not self.drive
            or obs.get("target_consistent") is not True
            or support is None
            or not support >= 0.80
        ):
            return obs
        node, first_stamp = self.j.confirmed
        old, _, epoch = lock.last_ray
        if (
            self.near_stamp != first_stamp
            or stamp <= first_stamp
            or not obs["match"]
            or obs["match"] in (node, self.j.previous_place)
            or self.here != node
            or epoch != generation
            or old.distance(pose) > 0.10
            or abs(math.remainder(old.yaw - pose.yaw, math.tau)) > math.radians(5)
            or abs(obs["target_x"] - lock.last_view[1]) > 60
            or not self.c.feedback.track.view(time.monotonic())["still"]
        ):
            return obs
        self.record(
            "arrival_alias",
            stamp=stamp,
            node=node,
            candidate=obs["match"],
            support=support,
        )
        self.mark("同一停车点双帧地标一致 · 沿用首帧地点编号")
        return dict(obs, match=node)

    def departed_after_scan(self):
        # A recovery pivot clears self.sent but does not undo measured translation.
        origin = self.j.previous_place or self.j.start
        return (
            origin
            and self.here == origin
            and self.executive.departure is not None
            and self.executive.left_previous(
                self.hint_pose, self.c.feedback.track.generation
            )
        )

    def observation_issue(self, obs, dest, stamp, jpeg):
        """Reject uncertain observations before they can change the route or start motion."""
        action, match = obs["action"], obs["match"]
        if action in ("help", "ambiguous"):
            return obs["evidence"]
        if action == "align":
            return "没有可用的路线转向依据"
        if "aim_x" in obs:
            issue = self.executive.visual_issue(obs, stamp)
            if issue:
                return issue
            if self.executive.exit_landmark and not self.trail.active:
                issue = self.executive.exit_issue(
                    obs, self.hint_pose, self.c.feedback.track.generation
                )
                self.record(
                    "departure_view",
                    stamp=stamp,
                    exit_path=obs.get("exit_path"),
                    aim_x=obs["aim_x"],
                    issue=issue,
                )
                # A visible landmark is not a commanded velocity. The motion
                # policy may propose a pivot or arc before translating.
                if issue and not obs.get("semantic"):
                    return issue
        if self.hint:
            if action == "arrived" and not self.hint["near"]:
                return "尚有未经过的返程路标，需对照当前路线"
            if action == "navigate" and (
                self.hint["near"] or abs(self.hint["turn_deg"]) >= 35
            ):
                return "航向或位置与路线冲突，需先原地核对方向"
        if dest and not self.hint and action == "navigate":
            if self.disconnected_route and (
                not match
                or match == self.here
                or not self.c.db.path(self.site, match, dest)
            ):
                return "当前地点没有相连路线，停车核对其他可接入地点"
            if match == dest or self.here == dest:
                return "在目标位置附近，需先核对是否到达"
            if (
                self.observed_path
                and match
                and match not in (self.here, self.observed_path[0])
            ):
                return "定位结果不在当前通路内，请重新定位"
        if not self.here and not match and dest:
            return "尚未定位到已记录路线"
        if action != "arrived":
            return None
        if dest and match != dest:
            return "尚未匹配指定返程或重访地点"
        if (
            self.j.current["kind"] == "go"
            and not dest
            and self.j.previous_place
            and (
                match == self.j.previous_place
                or (
                    not match
                    and not self.sent
                    and self.here == self.j.previous_place
                    and not self.departed_after_scan()
                )
            )
        ):
            return "本段不能沿用上一站的地点编号"
        if self.j.confirmed:
            node, first_stamp = self.j.confirmed
            if stamp <= first_stamp or different(self.reference, jpeg):
                return "两次到达观察缺少独立且一致的画面"
            if match and match != node:
                return "两帧地点编号冲突"
            if (
                not match
                and self.drive
                and not self.c.feedback.track.view(time.monotonic())["still"]
            ):
                return "缺少静止反馈，无法沿用停车点"
        return None

    def reconnect_route(self, guide, index, pose, generation, stamp, jpeg):
        # At rest only. The check can advance the cursor, never issue a motion.
        c = self.c
        with c.lock:
            self.check()
            if not self.executive.recover("路线接入"):
                raise RuntimeError("重复偏离路线，保留进度")
            keys = [m.id for m in guide.path[index - 1 : index + 1]]
            refs = [c.db.keyframe(self.site, k) for k in keys]
            other_marks = [
                m for i, m in enumerate(guide.path) if i < index - 2 or i > index + 1
            ]
            others = [
                c.db.keyframe(self.site, m.id)
                for m in sorted(other_marks, key=lambda m: m.pose.distance(pose))[:6]
            ]
        if not all(refs):
            raise RuntimeError("缺少路线接入参照")
        local = False
        try:
            local = bool(
                c.authorized
                and c.feedback.track.view(time.monotonic())["still"]
                and matches_edge(jpeg, refs, others)
            )
            if local:
                current, pic = self.frame_after(stamp)
                local = (
                    not different(pic, jpeg)
                    and matches_edge(pic, refs, others)
                    and c.feedback.track.view(time.monotonic())["still"]
                )
                stamp, jpeg = current, pic
        except (ValueError, cv2.error):
            local = False
        if not local:
            for _ in range(2):
                check = self.ask(
                    "reconnect", dict(frames=keys, forward=guide.forward), [jpeg, *refs]
                )
                if not check["same_leg"]:
                    raise RuntimeError("无法核实同一路段，保持停车")
                current, pic = self.frame()
                if current <= stamp or different(pic, jpeg):
                    raise RuntimeError("路线接入缺少独立且稳定的帧")
                stamp, jpeg = current, pic
        with c.lock:
            self.check()
            now = paired_pose(c.feedback.track, stamp)
            if (
                c.feedback.track.generation != generation
                or not now
                or pose.distance(now) > 0.15
                or guide.reconnect(now) != index
                or guide is not self.trail.active
            ):
                raise RuntimeError("接入点已变化，保留进度")
            guide.cursor = guide.target = index
            guide.turns = 0
            self.record(
                "route_reconnect",
                frames=keys,
                pose=vars(now),
                source="ORB" if local else "Qwen",
            )
            self.mark("已核对同一直线路段，停车重规划")

    def register_route(self):
        c = self.c
        with c.lock:
            self.check()
            if not (
                self.drive
                and c.authorized
                and len(self.trail.points) >= 3
                and self.trail.generation == c.feedback.track.generation
                and self.j.current["kind"] in ("go", "return", "revisit")
            ):
                return
            key = self.trail.points[-1].id
            if self.mapped_frame == key:
                return
            self.mapped_frame = key
            seq = c.db.spatial.sequences(c.db.db, self.site, self.trail.id)
            indices = c.db.spatial.models(self.site, self.trail.id)
            if indices:
                # Keep a continuous observation window within one odometry epoch.
                samples = c.db.db.execute(
                    "select id,x,y,yaw,jpeg from route_frames where site=? and run=? order by id desc limit 11",
                    (self.site, self.trail.id),
                ).fetchall()
        gaps = {}
        conflicts = set()
        started = time.monotonic()
        matches = match_sequences(*seq, self.sequence_cache)
        orb_ms = round(1000 * (time.monotonic() - started))
        fixes = {}
        if indices:
            from relocalize import register_maps

            try:
                fixes = register_maps(samples, indices, self.sfm_cache, gaps)
            except Exception as exc:
                self.record("sfm_unavailable", error=type(exc).__name__)
            for ref, (transform, pairs) in list(fixes.items()):
                if ref in matches and any(
                    math.dist(matches[ref][0].point(*src), dst) > 0.65
                    for src, dst in pairs
                ):
                    conflicts.add(ref)
                    del matches[ref], fixes[ref]
                    self.record("sfm_conflict", reference=ref)
            matches.update(fixes)
        with c.lock:
            self.check()
            if not c.authorized or self.trail.generation != c.feedback.track.generation:
                return
            self.record(
                "registration_cost",
                orb_ms=orb_ms,
                ms=round(1000 * (time.monotonic() - started)),
                frames=len(seq[0]),
                maps=len(indices),
            )
            matches = self.belief.update(self.trail.generation, key, matches, conflicts)
            self.record(
                "map_hypotheses",
                accepted=list(matches),
                alternatives={
                    k: len(m) for k, m in self.belief.tracks.items() if len(m) > 1
                },
            )
            self.sfm_refs = {k for k in fixes if not gaps.get(k) and k in matches}
            direct = {k: fixes[k][0] for k in self.sfm_refs}
            self.pivot_maps = {}
            prev, cur = self.trail.points[-2:]
            if (
                cur.id == key
                and getattr(self, "direct_at", None) == (self.j.index, prev.id)
                and not conflicts
                and cur.node is None
                and indices
                and samples
                and samples[0][4]
                and self.j.current["kind"] == "go"
                and not self.trail.active
            ):
                combined = route_memory.turn_fixes(
                    self.direct_maps, direct, prev.pose, cur.pose
                )
                self.pivot_maps = {
                    k: v
                    for k, v in combined.items()
                    if k not in direct and k not in fixes
                }
            self.direct_maps = direct
            self.direct_at = (self.j.index, key)
            if self.pivot_maps:
                self.record(
                    "pivot_observation", references=list(self.pivot_maps), frame=key
                )
            c.db.spatial.register(self.site, self.trail.id, matches, replace=True)
            for ref, (t, pairs) in matches.items():
                self.record(
                    "map_registered",
                    reference=ref,
                    pairs=pairs,
                    transform=vars(t),
                    source="COLMAP" if ref in fixes else "ORB",
                    odometry_gap=gaps.get(ref, 0),
                )

            if fixes:
                self.mark(
                    f"COLMAP 视觉定位 · 直接对齐 {len(self.sfm_refs)} 条，里程延续 {len(fixes) - len(self.sfm_refs)} 条"
                )

    def route_text(self):
        # A request to retrace one trip must not bind other trips or revisits.
        if sum(step["kind"] == "return" for step in self.j.steps) > 1 or (
            self.j.current["kind"] == "revisit"
            and any(step["kind"] == "return" for step in self.j.steps)
        ):
            return self.j.current["goal"]
        return self.text

    def project_survey(self, pose):
        scan = getattr(self.c, "scan", None)
        if (
            scan
            and self.grid
            and self.trail.generation == self.c.feedback.track.generation
        ):
            result = scan.project(self.grid, self.site, self.trail.id, pose)
        else:
            result = dict(reason="unavailable")
        self.record("dense_layer", **result)

    def survey_plan(self, candidate):
        if self.grid.survey:
            points = [(m.pose.x, m.pose.y) for m in candidate.path]
            self.record(
                "dense_path",
                revision=self.grid.survey[2],
                new_cells=self.grid.survey_cells(points),
                points=points,
            )

    def grid_candidate(self, guide, pose, generation, dest):
        self.grid = None
        self.grid_step = self.j.index
        self.route_attempts = 0
        self.departure_trace = None
        self.route_exhausted = False
        self.route_miss = None
        c = self.c
        if not (
            guide
            and self.drive
            and c.authorized
            and pose
            and dest
            and self.here
            and self.j.current["kind"] in ("return", "revisit")
            and self.trail.generation == generation
            and not retrace(self.route_text())
            and guide.path[-1].node == dest
            and guide.path[0].node in (None, self.here)
            and pose.distance(guide.path[0].pose) < 0.35
            and not c.db.spatial.closed(self.site, [self.here, *guide.nodes()])
            and not c.db.spatial.closed(self.site, [self.here, dest])
        ):
            return
        loop = ()
        if (
            self.j.current["kind"] == "revisit"
            and self.here == self.j.start
            and not c.db.spatial.closed(self.site, [dest, self.here])
        ):
            loop = measured_loop(guide, self.trail.points)
        self.grid = build_grid(
            c.db.db, self.site, self.trail.id, guide.path, self.sfm_refs, loop=loop
        )
        if not self.grid or not self.grid.permits(pose):
            return
        if pose.distance(guide.path[0].pose) < 0.10:
            self.grid.add_track(
                [(pose.x, pose.y), (guide.path[0].pose.x, guide.path[0].pose.y)]
            )
        start = Mark(guide.path[0].id, pose, self.here)
        end = guide.path[-1]
        baseline = GridGuide.make(self.grid, start, end, guide.refine_goal)
        candidate = baseline
        original = path_length(guide.path)
        self.project_survey(pose)
        if self.grid.survey:
            from route_grid import shortcut_decision

            prior_m = path_length(baseline.path) if baseline else None
            candidate = GridGuide.make(self.grid, start, end, guide.refine_goal)
            proposed_m = path_length(candidate.path) if candidate else None
            reason = shortcut_decision(
                prior_m,
                proposed_m,
                self.grid.permits(pose),
                self.grid.permits(end.pose),
                baseline_clear=not baseline
                or self.grid.supports_shortcut(baseline.path),
            )
            if reason not in ("shorter", "connection", "detour"):
                # Never clear a survey obstacle to recover an old route.
                # Keep the baseline only if every chord still has support.
                candidate = None
                if baseline and self.grid.supports_shortcut(baseline.path):
                    candidate = baseline
            self.record(
                "dense_comparison",
                reason=reason,
                baseline_m=prior_m,
                candidate_m=proposed_m,
                retained=bool(candidate),
            )
        length = path_length(candidate.path) if candidate else None
        self.record(
            "grid_candidate",
            path_id=path_id(candidate),
            map_revision=harness.revision(c.db.db, self.site),
            original_m=original,
            planned_m=length,
            sources=list(self.grid.sources),
            excluded=self.grid.exclusions,
            return_samples=len(loop),
        )
        if length and (
            length < original or not self.grid.supports_shortcut(guide.path)
        ):
            return candidate

    def supported_alternative(self, path):
        if (
            path
            and self.grid
            and self.grid.survey
            and not self.grid.supports_shortcut(path)
        ):
            self.record("dense_conflict", distance_m=path_length(path))
            return None
        return path

    def home_candidate(self, guide, pose, selection, history):
        """Use a real map shortcut if available. Otherwise give HOME to the live policy."""
        if not (
            self.drive
            and self.c.authorized
            and not self.search_phase
            and not self.executive.branches.returning
            and not self.stops
            and self.trail.points
            and self.j.start
            and not retrace(self.route_text())
            and guide.path[-1].node == self.j.start
            and self.trail.points[0].node == self.j.start
            and not self.c.db.spatial.closed(self.site, [self.here, self.j.start])
        ):
            return
        home = self.trail.points[0]
        bearing = self.grid.home_bearing(pose, home.pose) if self.grid else "unknown"
        self.record(
            "home_options",
            node=home.node,
            frame=home.id,
            distance_m=pose.distance(home.pose),
            bearing=bearing,
            history=bool(history),
            grid_m=path_length(selection.path) if selection else None,
        )
        if bearing == "blocked":
            return
        if history and (
            bearing != "observed"
            or path_length(history) <= pose.distance(home.pose) + 0.1
        ):
            return
        if selection and (
            bearing == "observed"
            or self.grid.uses_new_floor(selection.path)
            or (
                path_length(selection.path) <= 1.15 * pose.distance(home.pose)
                and self.grid.supports_shortcut(selection.path)
                and path_length(selection.path) < path_length(guide.path)
            )
        ):
            return
        # An empty map supplies no constraint on where the RGB policy may look.
        # Keep the map for recovery. Never paint the unmeasured chord as free.
        return HomeGuide(Mark(guide.path[0].id, pose, self.here), home)

    def adopt_grid(self, candidate, original):
        self.trail.active = candidate
        self.survey_plan(candidate)
        length = path_length(candidate.path)
        self.record(
            "grid_route",
            path_id=path_id(candidate),
            original_m=original,
            planned_m=length,
            sources=list(self.grid.sources),
            points=[[m.pose.x, m.pose.y] for m in candidate.path],
        )
        self.mark(f"通行栅格 A* · {original:.1f} → {length:.1f} 米")
        return candidate

    vicinity_goal = staticmethod(intent.vicinity_goal)

    scale_review = endpoint_policy.scale_review
    stationary_track = staticmethod(endpoint_policy.stationary_track)
    range_source = endpoint_policy.range_source
    grounded_stop = endpoint_policy.grounded_stop
    foreground_stop = endpoint_policy.foreground_stop
    read_endpoint = endpoint_policy.read_endpoint

    def observe(self, dest, recheck=None, *, detail=None):
        return observation_runtime.observe(
            self, dest, recheck, detail, different=different, paired_pose=paired_pose
        )

    def track_sighting(self, stamp, jpeg):
        # Keep a single reference in RAM, updated only on consecutive visibility.
        pose = paired_pose(self.c.feedback.track, stamp)
        if self.person and self.sent and pose:
            self.last_sighting = (stamp, jpeg, pose, self.c.feedback.track.generation)

    def commit_sighting(self):
        # Both callers hold the live lock through the final write and handoff.
        if self.v is None or self.c.worker is not self:
            return
        sight, self.last_sighting = self.last_sighting, None
        if not sight or not self.person:
            return
        stamp, jpeg, pose, generation = sight
        if generation != self.c.feedback.track.generation:
            return
        try:
            # Save only a coarse location thumbnail, as at the start of tracking.
            node = self.c.db.save(
                self.site, "观察点", thumb(jpeg, 48), self.person["last"]
            )
        except (OSError, sqlite3.Error):
            self.c.log.append("目击点保存失败")
            return
        self.person["last"] = node
        if self.tracking_first:
            self.c.first = deepcopy(self.person)
        self.here = self.telemetry.current = node
        self.record("last_seen", node=node, stamp=stamp, pose=vars(pose))

    def follow(self, obs, jpeg):
        c = self.c
        if obs["action"] == "person":
            with c.lock:
                self.check()
                self.sweeps = 0
                self.search_phase = None
                if not self.person:
                    self.person = dict(
                        goal=self.j.current["goal"], image=thumb(jpeg), last=None
                    )
                # Keep only a coarse, blurred background reference in the location DB.
                if obs["match"]:
                    self.here = obs["match"]
                elif self.sent or not self.here:
                    self.here = c.db.save(
                        self.site, "观察点", thumb(jpeg, 48), self.here
                    )
                self.sent = False
                self.person["last"] = self.here
                if self.tracking_first:
                    c.first = deepcopy(self.person)
                self.telemetry.current = self.here
            outcome = self.segment("tracking", obs["instruction"])
            if outcome == "lost":
                self.search_phase = "A"
                self.mark("已跟丢 3 秒，进入原地搜索")
            return
        if obs["action"] != "absent":
            return "未明确识别目标，任务未完成"
        if not self.search_phase:
            self.search_phase = "A"
            if self.person:
                self.mark("停车等待 3 秒")
                for _ in range(30):
                    self.frame()
                    time.sleep(0.1)
                return
        if self.sweeps >= 8:
            if self.search_phase == "near":
                return "目击点附近未找到目标"
            if not self.person or not self.person["last"]:
                return "未找到目标，也没有可用的目击点"
            self.search_phase = "B"
            self.mark("原地未找到，尝试返回最后目击点")
            return
        if not self.drive:
            return "预览 · 目标不在画面内，下一步需原地环视"
        self.mark(f"搜索 {self.search_phase} · 原地环视 {self.sweeps + 1}/8")
        stamp, pic = self.frame()
        self.hint_pose = paired_pose(c.feedback.track, stamp)
        if not self.hint_pose or different(pic, jpeg):
            return "环视缺少稳定画面或配对航向"
        self.reference = pic
        if self.execute_turn(45):
            self.sweeps += 1
            self.record("scan", phase=self.search_phase, sweep=self.sweeps)
        elif not self.executive.recover("环视画面变化"):
            return "环视未能核对方向，已停车"

    def trial_preflight(self, nav):
        prev = 0
        streak = 0
        for i in range(1, 9):
            stamp, jpeg = self.frame()
            while stamp <= prev:
                time.sleep(0.02)
                stamp, jpeg = self.frame()
            prev = stamp
            pred = nav.step(jpeg, self.telemetry.local)
            self.check()
            if pred["stop"]:
                return None
            x, y, w = pred["speed"]
            try:
                trial_speed(pred["speed"])
            except RuntimeError:
                streak = 0
            else:
                streak = (
                    streak + 1 if time.monotonic() - stamp <= MAX_FRAME_AGE_S else 0
                )
            self.mark(
                f"静止预检 {i}/8 · 连续直行 {streak}/3 · 建议速度 {x:.3f} / {y:.3f} / {w:.3f}"
            )
            if streak == 3:
                return stamp, jpeg
        raise RuntimeError("预检未连续获得 3 帧有效直行建议，未下发运动")

    def short_trial(self):
        c = self.c
        self.mark("短试 · 加载本机导航模型，不调用云端")
        nav = c.engines.open("vlnce", lambda: c.valid(self.v))
        try:
            with c.lock:
                self.check()
                self.telemetry.local = "Move straight forward a short distance and stop."
            initial = self.trial_preflight(nav)
            if initial is None:
                return "预检 STOP，不执行运动"
            self.wait_authorization()
            prev = max(initial[0], time.monotonic())
            while True:
                stamp, jpeg = self.frame()
                if stamp <= prev:
                    time.sleep(0.02)
                    continue
                prev = stamp
                if self.trial_deadline is None and different(initial[1], jpeg):
                    return "预检后画面改变，请重新准备短试"
                pred = nav.step(jpeg, self.telemetry.local)
                self.check()
                now = time.monotonic()
                if pred["stop"]:
                    break
                if self.trial_deadline is not None and now >= self.trial_deadline:
                    break
                speed = trial_speed(pred["speed"])
                if self.trial_deadline is None:
                    self.trial_deadline = now + 1.0
                self.emit(speed, stamp)
                with c.lock:
                    self.check()
                    self.telemetry.pred = dict(**pred, limited=speed)
                time.sleep(0.04)
            return "短试结束，请核对底盘反馈和实际停车"
        finally:
            self.brake()
            nav.close()

    def wait_authorization(self):
        if not self.drive:
            return
        c = self.c
        with c.lock:
            self.check()
            if not c.authorized:
                c.run_ready = True
                self.mark("等待点击「确认启动」 · 请准备遥控接管")
        until = time.monotonic() + 120
        while time.monotonic() < until:
            self.frame()
            with c.lock:
                self.check()
                if c.authorized and time.monotonic() - c.last_beat < 0.28:
                    if not c.motor:
                        c.motor = Motor()
                    c.motor.check()
                    if c.motor.ready:
                        return
            time.sleep(0.05)
        raise RuntimeError("等待运行授权超时，请重新下发任务")

    @property
    def clock(self):
        return time

    # The controller clock and segment runner share a single command gateway.
    def arm_plan(self, course, pred, stamp, row, veto, issued):
        motion_runtime.arm_plan(
            self, course, pred, stamp, row, veto, issued, paired_pose
        )

    def inspect_flank(self):
        return motion_runtime.inspect_flank(self, paired_pose)

    def emit(self, speed, stamp, deadline=None, *, path=None, tracking=None):
        return motion_runtime.emit(self, speed, stamp, deadline, path, checked_velocity, tracking)

    control_tick = motion_runtime.control_tick
    front_reading = motion_runtime.front_reading
    stop_front = motion_runtime.stop_front
    yield_flank = motion_runtime.yield_flank
    departure_command = motion_runtime.departure_command
    confirm_stop = motion_runtime.confirm_stop
    brake = motion_runtime.brake
    await_stop = motion_runtime.await_stop
    discard_late = motion_runtime.discard_late

    def start_review(self, task, instruction, jpeg):
        with self.c.lock:
            ref = (
                self.person["image"]
                if task == "tracking" and self.person
                else self.review_ref
            )
            images = [jpeg, ref] if ref else [jpeg]
            ctx = dict(current=self.j.current.copy(), instruction=instruction)
            self.review_thread, veto = decision_runtime.start_review(
                self._decision_ports(), self.ask_once, ctx, images
            )
            return veto

    def check_route(self, *, model_stop=False):
        """Called under the control lock, including while LightNav is busy."""
        guide = self.watch_guide
        if (
            self.watch_visual
            and self.approach_watch
            and not self.route_hit
            and self.sent
        ):
            self.check()
            track = self.c.feedback.track
            self.trail.bind(track.generation)
            if track.rows and self.approach_watch.update(Pose.from_row(track.rows[-1])):
                if self.approach_watch.final_budget is not None:
                    self.park_goal("close_after_review")
                    return True
                if self.approach_watch.close and not self.approach_watch.review_only:
                    self.park_goal("observation_position")
                    return True
                if model_stop:
                    return False
                self.route_hit = self.approach_due = True
                self.brake()
                self.mark("接近或偏离原目标观察位，停车重新定位")
                return True
        if not guide or self.route_hit:
            return self.route_hit
        self.check()
        track = self.c.feedback.track
        self.trail.bind(track.generation)
        if not track.rows:
            return False
        pose = Pose.from_row(track.rows[-1])
        if isinstance(guide, GridGuide) and self.grid and self.grid.survey:
            if not self.c.scan or not self.c.scan.consistent(
                self.grid, self.trail.id, pose
            ):
                self.brake()
                self.route_hit = self.grid_deviation = True
                self.record("dense_alignment_lost", pose=vars(pose))
                return True
            cell = self.grid.cell((pose.x, pose.y))
            if (
                self.grid.permits(pose)
                and self.grid.extra[cell[::-1]]
                and cell not in self.grid.crossed
            ):
                self.grid.crossed.add(cell)
                self.record(
                    "dense_traversal",
                    new_cells=1,
                    revision=self.grid.survey[2],
                    pose=vars(pose),
                    cell=cell,
                )
        if isinstance(guide, GridGuide) and (
            not self.grid or not self.grid.permits(pose)
        ):
            # An alignment pivot can move the base off its starting cell
            # before prediction 1. Reattach only via continuous measured rows.
            if (
                self.grid
                and not self.sent
                and pose.distance(guide.path[0].pose) <= 0.25
                and self.grid.rejoin(track.route_tail, pose)
            ):
                self.record("grid_pivot_rejoin", pose=vars(pose))
                return False
            self.route_hit = self.grid_deviation = True
            self.departure_trace = (track.generation, self.grid, tuple(track.rows))
            self.brake()
            self.record("grid_exit", pose=vars(pose))
            return True
        if (
            self.final_origin
            and self.sent
            and self.j
            and self.j.current["kind"] == "revisit"
            and self.trail.active is guide
            and guide.path[-1].node == self.j.destination()
            and boundary.diverging(self.final_origin, pose, guide.path[-1].pose)
        ):
            self.route_hit = True
            self.brake()
            index = self.j.index
            self.final_rechecks[index] = 1 + self.final_rechecks.get(index, 0)
            self.record(
                "bound_turn_away", pose=vars(pose), count=self.final_rechecks[index]
            )
            self.mark("重访末段转离目标，停车重新对准")
            return True
        if isinstance(guide, HomeGuide) and self.sent:
            self.telemetry.guidance = dict(guide.hint(pose), can_align=False)
            if self.grid and not self.grid.permits(pose):
                # Extend the recovery network along continuous feedback only.
                self.grid.rejoin(track.rows, pose)
            blocked = bool(
                self.grid and self.grid.home_obstructed(pose, guide.path[-1].pose)
            )
            if not guide.reached(pose) and (blocked or guide.travel(pose)):
                guide.replan = True
                self.route_hit = True
                self.brake()
                self.record(
                    "home_replan", pose=vars(pose), best_m=guide.best, blocked=blocked
                )
                self.mark(
                    "起点方向有已知障碍，停车重新选路"
                    if blocked
                    else "返程未继续接近起点，停车重新选路"
                )
                return True
        previous = guide.target
        if not guide.reached(pose):
            return False
        # A past STOP is evidence at the old position only. Retire it after a
        # subsequently authorized approach actually reaches a measured waypoint.
        if (
            self.stops
            and self.route_miss
            and self.route_miss[0] == self.stops
            and self.j
            and self.j.current["kind"] in ("return", "revisit")
            and self.trail.active is guide
            and self.sent
            and self.c.authorized
            and not model_stop
            and not (self.telemetry.pred or {}).get("stop")
            and self.route_miss[1].distance(pose) >= 0.35
            and self.route_miss[1].distance(guide.path[previous].pose)
            - pose.distance(guide.path[previous].pose)
            >= 0.25
        ):
            self.record(
                "route_progress",
                stops=self.stops,
                pose=vars(pose),
                frame=guide.path[previous].id,
            )
            self.stops = 0
            self.route_miss = None
        # Keep this LightNav session and the original command expiry. A new
        # waypoint by itself never emits a command or overrides model STOP.
        if (
            self.j
            and self.j.current["kind"] in ("return", "revisit")
            and self.trail.active is guide
            and type(guide) in (Guide, GridGuide)
            and self.c.authorized
            and self.sent
            and not self.stops
            and not self.rotated
            and not self.exit_conflict
            and not model_stop
            and not (self.telemetry.pred or {}).get("stop")
            and (
                guide.continue_edge(pose, previous)
                or (type(guide) is Guide and guide.roll_dense(pose, previous))
            )
        ):
            next_mark = guide.path[guide.target]
            self.hint = dict(guide.target_hint(pose), can_align=False)
            self.telemetry.guidance = deepcopy(self.hint)
            self.record(
                "route_continue",
                previous=guide.path[previous].id,
                frame=next_mark.id,
                pose=vars(pose),
            )
            return False
        self.route_hit = True
        self.brake()
        distance = pose.distance(guide.path[-1].pose)
        terminal = guide.cursor == len(guide.path) - 1 and guide.terminal_near(pose)
        if isinstance(guide, ViewpointGuide):
            terminal = False
            label = "观察短段结束"
        else:
            label = (
                "终点候选"
                if terminal
                else "终点候选 · 方向偏差，需重新对准"
                if guide.cursor == len(guide.path) - 1
                else "路线进度更新"
            )
        self.record(
            "route_stop",
            terminal=terminal,
            goal_distance_m=distance,
            frame=guide.path[guide.target].id,
            pose=vars(pose),
        )
        self.mark(f"{label} · 距终点约 {distance:.2f} m，停车看图核验")
        return True

    def segment(self, task, instruction):
        hooks = segment_runtime.Hooks(
            time,
            TargetCheck,
            LegContext,
            different,
            paired_pose,
            checked_velocity,
            StalePrediction,
            MAX_FRAME_AGE_S,
        )
        return segment_runtime.execute(self, task, instruction, hooks)
