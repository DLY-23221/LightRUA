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
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import httpx
import numpy as np
from jsonschema import ValidationError
from PIL import Image

import adapters
import instance
import route_memory
from atlas import transforms
from course import ContinuousCourse
from navtrace import Sightings
from drive import Motor
from exploration import bearing
from feedback import TESTING, Feedback
from fusion import RouteVision, window
from local_vision import Retriever
from motor_bridge import COMMAND_TIMEOUT_S, checked_velocity
from navigation import (
    Executive,
    Progress,
    approach_angle,
    corridor_check,
    departure_angle,
    defer_pivot,
    departure_overlap,
    disputed_side,
    landmark_goal,
    reference_conflict,
)
from planner import (
    InvalidDecision,
    Journey,
    Places,
    archive_thumb,
    arrival_edge,
    decide,
    distance_review,
    image_layout,
    local_goal,
    model_for,
    route_instruction,
    thumb,
)
import task_graph
import vocabulary
import boundary
from location_belief import Belief
from skill_tree import SkillTree
from recovery_plan import LABELS, Recovery, retreat_edge
from route_grid import GridGuide, build_grid, measured_loop
from route_grid import preview as grid_preview
from rua_runtime import MissionTools
from spatial import (
    SequenceCache,
    match_sequences,
    matches_edge,
    path_length,
    retrace,
    simplify_return,
    smooth_corridor,
)
from streams import INTERFACE, Camera, Engines, sample_history
from teaching import Teaching
from trail import (
    Guide,
    HomeGuide,
    Mark,
    Pose,
    Trail,
    ViewpointGuide,
    paired_pose,
    viewpoint,
)
from turns import Turn, compile_turns, pure_turn

ZERO = [0, 0, 0]
MAX_FRAME_AGE_S = 0.65
NEW_VIEW = "视角已更新。重新定位当前目标，不能用旧图证明到达。"


class EndpointReview(NamedTuple):
    step: int
    first_stamp: float
    generation: int
    pose: Pose
    after: float
    location: tuple[int, int] | None = None
    range_source: str = "semantic"


def link_up():
    """Linux physical carrier. Unknown does not substitute for SDK feedback."""
    try:
        return bool(int((Path("/sys/class/net") / INTERFACE / "carrier").read_text()))
    except (OSError, ValueError):
        return None


def decision_error(name, exc):
    """Report field names, never values or the raw model response."""
    if isinstance(exc, InvalidDecision):
        return str(exc)
    field = ".".join(str(k) for k in exc.absolute_path) or name
    if exc.validator in ("required", "additionalProperties") and isinstance(
        exc.instance, dict
    ):
        missing = [k for k in exc.schema.get("required", []) if k not in exc.instance]
        extra = [k for k in exc.instance if k not in exc.schema.get("properties", {})]
        issues = []
        if missing:
            issues.append("缺少字段 " + "、".join(missing))
        if extra:
            # Extra names are untrusted. Only repeat known schema/context
            # names in logs and in the corrective prompt.
            known = {
                "exit_landmark",
                "bearing_deg",
                "identity",
                "sightings",
                "upcoming",
                "branches",
                "prior_sighting",
                "map_hint",
                "past_sightings",
                "strategy",
                "locked_identity",
                "exit_path",
                "exit_evidence",
                "target_x",
                "target_visible",
                "target_identity",
                "target_consistent",
                "near_ramp",
                "ramp_path",
                "ramp_evidence",
                "clear_leg",
                "aim_x",
                "object_en",
                "reference_en",
                "instruction",
                "action",
                "scene",
                "evidence",
                "match",
                "previous_place",
                "left_previous",
            }
            labels = sorted(known.intersection(extra))
            if len(labels) < len(extra):
                labels.append("未声明的键")
            issues.append("多余字段 " + "、".join(labels))
        if issues:
            return field + " · " + "，".join(issues)
    reason = f"{field} · {exc.validator}"
    if exc.validator == "maxLength":
        reason += f" · 最多 {exc.validator_value} 个字符（含空格）"
    elif exc.validator == "enum" and len(exc.validator_value) <= 10:
        reason += " · 可选 " + "、".join(map(str, exc.validator_value))
    elif exc.validator == "type":
        reason += f" · 应为 {exc.validator_value}"
    return reason


class StalePrediction(RuntimeError):
    """The current inference cannot be used for motion."""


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


class Live:
    def __init__(self, path, enabled=False, trial_only=False):
        self.lock = threading.RLock()
        self.feedback = Feedback(
            self.lock, None if path == ":memory:" else Path(path).parent / "trials"
        )
        self.db = Places(path)
        self.teach = Teaching(self.db.db)
        self.vision = Retriever(None) if path == ":memory:" else Retriever()
        self.use_lotis = path != ":memory:"
        self.use_world = path != ":memory:" and os.getenv("LIGHTRUA_WORLD", "1") == "1"
        self.retrieval = self.hint = None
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
        self.active = False
        self.version = uuid.uuid4().hex
        self.owner = None
        self.last_seen = self.last_beat = self.pulse = 0
        self.site = "默认场地"
        self.first = None
        self.driving = False
        self.log = deque(maxlen=50)
        self.status = "待命"
        self.text = self.scene = self.local = ""
        self.steps = []
        self.index = self.calls = 0
        self.cloud = dict(
            model="", ms=None, background=0, local_checks=0, local_plan=False
        )
        self.predictions = self.skipped = 0
        self.pred = None
        self.authorized = False
        self.paused = False
        self.paused_run = None
        self.current = None

    def note(self, message):
        self.status = message
        self.log.append(datetime.now().strftime("%H:%M:%S") + "  " + message)
        if self.active and self.worker and self.worker.v == self.version:
            self.worker.record("status", message=message)

    def valid(self, version):
        return self.active and version == self.version

    def check(self, version):
        if not self.valid(version):
            raise InterruptedError()

    def mark(self, version, text):
        with self.lock:
            self.check(version)
            if self.status != text:
                self.note(text)

    def finish(self, message, *, lost_link=False):
        worker = self.worker if self.active else None
        if lost_link and worker:
            worker.record("link_down", interface=INTERFACE)
        self.active = False
        self.authorized = False
        self.last_beat = 0
        self.version = uuid.uuid4().hex
        if self.driving or "预览" not in message:
            self.pred = None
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
        if worker and worker.drive:
            for call_id, name in worker.calls_in_flight.items():
                worker.record("cloud_cancel", call_id=call_id, tool=name)
            worker.calls_in_flight.clear()
            worker.commit_sighting()
            if self.fault and self.stop_fault_at is not None:
                self.stop_fault_run = (worker.site, worker.trail.id)
            worker.record("finish", message=self.fault or message)
            worker.flush()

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
            if self.active and self.driving and link_up() is False:
                self.finish(
                    f"{INTERFACE} 链路中断，任务终止，请现场核实停车",
                    lost_link=True,
                )
                return
            try:
                self.feedback.check(now)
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
                self.paused_run = None
                self.paused = False
            if not self.active:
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
                        if not self.worker.check_route():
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
                self.finish(f"{stage}异常（{detail}），已终止任务，请现场核实停车")

    def spatial_view(self, selected=None):
        with self.lock:
            worker = self.worker
            track = self.feedback.track
            robot, plan, kind = None, [], ""
            active = (
                self.active
                and self.driving
                and isinstance(worker, Run)
                and worker.site == self.site
            )
            if active:
                selected = worker.trail.id
                if (
                    worker.trail.generation == track.generation
                    and track.rows
                    and track.view(time.monotonic())["fresh"]
                ):
                    pose = Pose.from_row(track.rows[-1])
                    robot = [pose.x, pose.y, pose.yaw]
                    guide = worker.trail.active
                    if guide:
                        plan = [robot[:2]] + [
                            [m.pose.x, m.pose.y] for m in guide.path[guide.cursor :]
                        ]
                        kind = (
                            "起点方位 · LightNav 自主返程"
                            if isinstance(guide, HomeGuide)
                            else "栅格 A* 引导"
                            if isinstance(guide, GridGuide)
                            else "路线引导"
                        )
                    elif worker.plan and worker.plan["expiry"] > time.monotonic():
                        p = worker.plan
                        start = p.get("origin")
                        if start:
                            a, b = math.cos(start.yaw), math.sin(start.yaw)
                            plan = [[start.x, start.y]] + [
                                [start.x + a * x - b * y, start.y + b * x + a * y]
                                for x, y, _ in (p["pred"].get("waypoints") or [])
                            ]
                            kind = "LightNav 预测"
            key = (self.site, selected, self.db.db.total_changes, active)
            if getattr(self, "map_key", None) != key:
                self.map_data = self.db.spatial.snapshot(self.site, selected)
                self.map_preview = (
                    None
                    if active
                    else grid_preview(
                        self.db.db,
                        self.site,
                        self.map_data["run"],
                        self.map_data["track"],
                    )
                )
                self.map_key = key
            data = self.map_data
            itinerary = []
            if active and worker.observed_path and not worker.trail.active:
                itinerary = [worker.here, *worker.observed_path]
                if not plan:
                    for a, b in zip(itinerary, itinerary[1:]):
                        edge = next(
                            (e for e in data["paths"] if (e["a"], e["b"]) == (a, b)),
                            None,
                        )
                        if not edge:
                            break
                        plan.extend(edge["points"])
                        kind = "已知通路规划"
            return dict(
                data,
                active=active,
                robot=robot,
                plan=plan,
                plan_kind=kind,
                itinerary=itinerary,
                costmap=worker.grid.overlay()
                if active
                and worker.grid
                and worker.j
                and worker.grid_step == worker.j.index
                and worker.trail.generation == track.generation
                else self.map_preview,
            )

    def snapshot(self, tab):
        with self.lock:
            if self.owner == tab:
                self.last_seen = time.monotonic()
            try:
                stamp, _ = self.camera.latest()
                age = round((time.monotonic() - stamp) * 1000)
            except RuntimeError:
                age = None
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
                steps=self.steps,
                index=self.index,
                calls=self.calls,
                cloud=self.cloud.copy(),
                predictions=self.predictions,
                skipped=self.skipped,
                models=dict(plan=adapters.MODEL, observe=adapters.MODEL),
                scene=self.scene,
                local=self.local,
                pred=self.pred,
                log=list(self.log),
                graph=self.db.view(self.site),
                long_memory=self.db.store.summary(self.site),
                passages=self.db.edges(self.site),
                execution=self.worker.executive.context()
                if isinstance(self.worker, Run)
                else None,
                route_key=self.db.last_frame(self.site),
                guidance=self.hint,
                retrieval=self.retrieval,
                matcher=self.vision.backend,
                current=self.current,
                engine=self.engines.task,
                paused=self.paused,
            )

    def command(
        self, action, tab, text="", site="", version=None, pulse=0, sent_ms=None
    ):
        with self.lock:
            if action in ("authorize", "heartbeat"):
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
                self.pulse = pulse
                self.last_beat = now
                if not self.authorized:
                    self.note("已确认启动 · 请保持监护")
                self.authorized = True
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
                self.paused_run = self.worker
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
                    self.retrieval = self.hint = None
                    self.site = site.strip()
                    self.first = self.current = self.paused_run = self.worker = (
                        self.pred
                    ) = None
                    self.paused = False
                    self.steps = []
                    self.log.clear()
                    self.scene = self.text = self.local = ""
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
                text = old.text
                action = "drive" if old.drive else "preview"
            recovery = None
            if (
                not old
                and action in ("preview", "drive")
                and text.startswith("恢复任务 ")
            ):
                found = re.fullmatch(r"恢复任务 ([0-9a-f]{32}) · .+", text, re.S)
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
            self.version = uuid.uuid4().hex
            self.pred = None
            self.text = text
            self.retrieval = self.hint = None
            self.local = self.scene = ""
            self.index = self.calls = 0
            self.cloud = dict(
                model="", ms=None, background=0, local_checks=0, local_plan=False
            )
            self.predictions = self.skipped = 0
            self.steps = []
            self.current = None
            self.note(
                "启动实机任务，预检后请确认启动" if self.driving else "启动只读预览"
            )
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
            self.db.close()
        self.engines.close()


def recovery_text(run, steps):
    return f"恢复任务 {run} · " + " → ".join(s["goal"] for s in steps)


class Run(threading.Thread):
    def __init__(self, c, old=None):
        super().__init__(daemon=True)
        self.c = c
        self.v = c.version
        self.site = c.site
        self.text = c.text
        self.drive = c.driving
        self.picture_ids = list(
            dict.fromkeys(
                int(k)
                for k in re.findall(
                    r"(?:地点|画面|图片|照片)\s*[#＃]?\s*(\d+)", self.text
                )
            )
        )
        self.review_thread = None
        self.review_ref = None
        self.trial_deadline = None
        # Explicit turns resume their measured progress. Route alignment is recomputed
        # from a fresh pose after a pause, so it must not inherit the previous yaw target.
        self.turn = (
            old.turn
            if old and old.j and not old.j.done and old.j.current["kind"] == "turn"
            else None
        )
        self.trail = old.trail if old else Trail()
        self.route_vision = RouteVision()
        self.route_vision.disabled = not c.use_lotis
        self.calls_in_flight = {}
        self.archive_history = os.getenv("LIGHTRUA_ARCHIVE_HISTORY") == "1"
        self.pending_rgb = []
        self.leg_frames = deque(maxlen=16)
        self.approach_frames = deque(maxlen=18)
        self.instance_seed = self.instance_key = self.instance_support = None
        self.instance_frames = []
        self.endpoint_checks = set()
        self.endpoint_pending = None
        self.continuation = None
        self.pending = []
        self.record("resume" if old else "start", text=self.text)
        self.watch_guide = None
        self.waiting_fork = None
        self.watch_visual = self.visual_leg = False
        self.visual_hint = None
        self.observation_pose = None
        self.observation_rgb = None
        self.pending_rays = []
        self.survey_samples = []
        self.mapped_frame = None
        self.view_steps = old.view_steps if old else {}
        self.replans = old.replans if old else []
        self.outcomes = old.outcomes if old else []
        self.last_recovery = None
        self.exit_conflict = False
        self.executive = old.executive if old else Executive()
        self.executive.pending_aim = None
        self.executive.landmark.independent = False
        self.observed_path = []
        self.disconnected_route = False
        self.block_candidate = None
        self.plan = None
        self.progress = None
        self.rotated = False
        self.route_hit = False
        self.hint = None
        self.j = old.j if old else None
        self.location_candidate = None
        self.near_stamp = None
        self.last_sighting = None
        self.here = old.here if old else None
        self.person = old.person if old else None
        self.search_phase = old.search_phase if old else None
        self.sweeps = old.sweeps if old else 0
        self.memory = deque(maxlen=8)
        self.reference = None
        self.sent = bool(old and old.sent)
        self.stops = 0
        self.deadline = time.monotonic() + 1800
        self.sfm_cache = {}
        self.sequence_cache = SequenceCache()
        self.belief = Belief()
        self.sfm_refs = set()
        self.direct_maps = {}
        self.pivot_maps = {}
        self.growth = None
        self.growth_origin = None
        self.pending_approach = None
        self.box_flow = self.aim_pixel = None
        self.edge_watch = self.edge_view = None
        self.park_scale = False
        self.park_box = False
        self.park_check = old.park_check if old else None
        self.park_watch = None
        self.local_range_stamp = None
        self.approach_watch = None
        self.approach_due = False
        self.approach_checks = set(old.approach_checks) if old else set()
        self.goal_estimate = route_memory.GoalEstimate()
        self.final_origin = None
        self.final_rechecks = old.final_rechecks.copy() if old else {}
        self.reoriented = set(old.reoriented) if old else set()
        self.grid = old.grid if old else None
        self.grid_step = old.grid_step if old else None
        self.route_attempts = old.route_attempts if old else 0
        self.departure_trace = None
        self.route_exhausted = False
        self.route_miss = None
        self.grid_deviation = False
        self.tools = MissionTools(self)
        self.tree = SkillTree()

    def record(self, kind, **data):
        # Only lightweight data under the live lock. Images already have a
        # per-site store; don't duplicate them or serialize transport headers.
        if self.drive:
            self.pending.append(
                dict(
                    kind=kind,
                    t=time.monotonic(),
                    at=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                    step=self.c.index,
                    **data,
                )
            )

    def checkpoint(self):
        j = self.j
        if not self.drive or not j.start:
            return
        steps = [s.copy() for s in j.steps[j.index :]]
        saved = j.saved.copy()
        if steps and steps[0]["kind"] == "face":
            # A new run cannot assume it is still at the previous stop.
            home = steps[0].get("home", j.start)
            goal = f"重访原起点 · 地点 {home}"
            steps.insert(0, dict(kind="revisit", goal=goal))
            saved[goal] = home
        for s in steps:
            if s.get("native_instruction"):
                # Recovery from disk must not replay a traversal from a different pose.
                s.pop("native_instruction")
                s.pop("dispatched", None)
            if s["kind"] == "face":
                s.setdefault("home", j.start)
                if s.get("initial") or landmark_goal(s["target"]) in saved:
                    s.setdefault("source_run", self.trail.id)
            if s["kind"] == "return":
                s.update(kind="revisit", goal=f"重访原起点 · 地点 {j.start}")
                saved[s["goal"]] = j.start
        draft = recovery_text(self.trail.id, steps)
        if (
            not steps
            or len(draft) > 500
            or any(s["kind"] not in ("go", "revisit", "face") for s in steps)
        ):
            draft = ""
        self.record(
            "checkpoint",
            completed=j.index,
            remaining=steps,
            visits=list(j.visits),
            descriptions=j.descriptions,
            bindings={
                str(k + len(steps) - len(j.steps)): v
                for k, v in j.bindings.items()
                if k >= j.index
            },
            saved=saved,
            last=j.last,
            previous_place=j.previous_place,
            draft=draft,
        )
        self.flush()

    def sample_image(self, stamp, jpeg, task, *, review=None, history=False):
        # Only retain downsampled VLN observations, never a tracking sequence.
        # JPEG work happens outside the motor lock. Write at the next stop.
        if not self.drive or not self.c.authorized or task != "vlnce":
            return
        size, detail_x = image_layout(*review) if review else (384, None)
        pic = (
            thumb(jpeg, size)
            if review
            else archive_thumb(jpeg)
            if not history or self.archive_history
            else None
        )
        with self.c.lock:
            self.check()
            if review:
                self.record(
                    "review_frame",
                    tool=review[0],
                    stamp=stamp,
                    detail_x=detail_x,
                    full_size=size,
                )
            if pic is not None:
                self.pending_rgb.append((self.site, self.trail.id, stamp, pic))
            if self.watch_visual and self.j and not history and not review:
                track = self.c.feedback.track
                if (
                    self.instance_key
                    and self.instance_key[:2] == (self.j.index, track.generation)
                    and len(self.instance_frames) < 48
                ):
                    self.instance_frames.append((stamp, pic))
                pose = paired_pose(track, stamp)
                if pose:
                    self.approach_frames.append(
                        (self.j.index, track.generation, stamp, pose, pic)
                    )
            if self.watch_visual or self.watch_guide:
                self.leg_frames.append((stamp, jpeg))
        return pic

    def flush(self):
        if not self.pending:
            return
        try:
            self.c.db.append_events(self.site, self.trail.id, self.pending)
            if self.pending_rgb:
                with self.c.db.db as db:
                    db.executemany(
                        "INSERT OR IGNORE INTO run_rgb VALUES(?,?,?,?)",
                        self.pending_rgb,
                    )
        except (sqlite3.Error, ValueError, TypeError):
            self.c.log.append("任务记录写入失败，本段回放可能不完整")
        self.pending_rgb.clear()
        self.pending.clear()

    def check(self):
        self.c.check(self.v)
        if time.monotonic() > self.deadline:
            raise RuntimeError("30 分钟任务预算已用尽")

    def mark(self, msg):
        self.c.mark(self.v, msg)

    def frame(self):
        self.check()
        return self.c.camera.latest()

    def frame_after(self, stamp):
        # RPC capture and the controller run at different rates.
        for _ in range(40):
            current = self.frame()
            if current[0] > stamp:
                return current
            time.sleep(0.02)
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

    def ask(self, name, context, images):
        corrected = False
        for attempt in range(3):
            try:
                return self.ask_once(name, context, images)
            except (ValidationError, InvalidDecision) as exc:
                self.check()
                reason = decision_error(name, exc)
                if corrected or attempt == 2:
                    raise RuntimeError(
                        f"千问返回格式不合规 · {reason}，未采用该决策"
                    ) from None
                self.mark(f"千问格式校验失败 · {reason}，停车重新请求")
                context = dict(
                    context,
                    correction=f"上次校验失败 {reason}。请重新返回完整工具参数，只填定义内的必填字段，不复制输入参照。字符串非空且简短，禁止猜测可通行性。",
                )
                corrected = True
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.RemoteProtocolError,
                httpx.ReadError,
            ) as exc:
                self.check()
                reason = (
                    "响应超时" if isinstance(exc, httpx.ReadTimeout) else "连接失败"
                )
                if attempt == 2:
                    raise RuntimeError(
                        f"千问{reason} · 已尝试 3 次 · {type(exc).__name__}，请检查网络"
                    ) from None
                self.mark(
                    f"千问{reason} · {type(exc).__name__} · 停车重试 {attempt + 1}/2"
                )
                time.sleep(0.5 * (attempt + 1))
                self.check()
            except httpx.HTTPStatusError as exc:
                self.check()
                raise RuntimeError(
                    f"千问服务返回 HTTP {exc.response.status_code}，请检查接口权限或额度"
                ) from None
            except httpx.RequestError as exc:
                raise RuntimeError(
                    f"千问请求中断 · {type(exc).__name__}，请检查网络"
                ) from None

    def ask_once(self, name, context, images):
        c = self.c
        model = model_for(name, context)
        with c.lock:
            self.check()
            if c.calls >= 60:
                raise RuntimeError("已到 60 次云端调用上限")
            c.calls += 1
            call_id = uuid.uuid4().hex
            self.calls_in_flight[call_id] = name
            self.record("cloud_start", call_id=call_id, tool=name, model=model)
            if name == "review":
                c.cloud["background"] += 1
            else:
                self.mark(
                    (
                        {
                            "plan": "千问拆解任务",
                            "translate_route": "千问翻译连续路线",
                        }.get(name, "停车核验画面")
                    )
                    + f" · 第 {c.calls} 次请求 · {model}"
                )
        started = time.monotonic()
        out = None
        error = validation = None
        try:
            if (
                self.j
                and not self.j.done
                and "session" not in context
                and name != "plan"
            ):
                context = dict(
                    context,
                    session=dict(
                        step=self.j.index,
                        home=self.j.start,
                        last_verified=self.j.previous_place,
                        visited=self.j.visits[-6:],
                        bound_destination=self.j.destination(),
                    ),
                )
            out = decide(name, context, images)
        except Exception as exc:
            error = type(exc).__name__
            if isinstance(exc, (ValidationError, InvalidDecision)):
                validation = decision_error(name, exc)
            raise
        finally:
            with c.lock:
                if c.valid(self.v):
                    self.calls_in_flight.pop(call_id, None)
                    c.cloud.update(
                        model=model, ms=round(1000 * (time.monotonic() - started))
                    )
                    self.record(
                        "cloud",
                        call_id=call_id,
                        tool=name,
                        model=model,
                        ms=c.cloud["ms"],
                        answer=out,
                        error=error,
                        validation=validation,
                        guide=context.get("route"),
                        candidates=context.get("references"),
                        retry=context.get("relocalize"),
                        execution=context.get("execution"),
                        localization=context.get("localization"),
                        map_hint=context.get("map_hint"),
                        prior_sighting=context.get("prior_sighting"),
                        locked_identity=context.get("locked_identity"),
                    )
                    if name != "review" and not c.motor:
                        self.flush()
        self.check()
        return out

    def run(self):
        try:
            self.run_mission()
        finally:
            try:
                self.close_continuation()
            finally:
                self.tree.close()
                self.tools.close()
                self.route_vision.close()

    def close_continuation(self):
        leg, self.continuation = self.continuation, None
        if leg and leg.nav is not None:
            leg.nav.close()

    def run_mission(self):
        self.tools.begin(adapters.MODEL)
        normal = False
        try:
            message = self.execute()
            normal = True
        except InterruptedError:
            return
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
                self.c.finish(message)

    def execute(self):
        c = self.c
        if self.drive and c.trial_only:
            return self.short_trial()
        if self.j is None:
            try:
                direct = pure_turn(self.text)
            except ValueError as exc:
                return str(exc)
            if direct:
                self.j = Journey([direct], None)
        if self.j is None:
            with c.lock:
                self.check()
                known = c.db.known_places(self.site, self.text)
            context = dict(instruction=self.text)
            if known:
                context["known_places"] = known
            # A named final revisit must survive interruption and a change of start pose.
            target = re.search(
                r"(?:^|然后|最后|再|[，,。])\s*(?:重访|回到|返回|回去到)地点\s*[#＃]?\s*(\d+)\s*(?:并|后)?(?:停下|停车|停止)?(?:[，,。]\s*注意[^，,。]*)?[。.!！\s]*$",
                self.text,
            )
            images = [self.frame()[1]]
            if self.picture_ids:
                with c.lock:
                    self.check()
                    names = {n["id"]: n["name"] for n in c.db.view(self.site)["nodes"]}
                    if any(k not in names for k in self.picture_ids):
                        return "当前场地没有该地点编号，请检查地点记忆"
                    if len(self.picture_ids) > 5:
                        return "请将引用的地点分成每次最多五个"
                    context["references"] = [
                        dict(id=k, scene=names[k]) for k in self.picture_ids
                    ]
                    images.extend(c.db.photo(self.site, k) for k in self.picture_ids)
            if target:
                node = int(target[1])
                context["saved_place"] = dict(id=node, scene=names[node])
            steps, local = self.tools.call("plan_mission", context, images)
            try:
                steps = compile_turns(self.text, steps)
            except ValueError as exc:
                return str(exc)
            if local:
                with c.lock:
                    self.check()
                    c.cloud["local_plan"] = True
                    self.record("local_plan", steps=steps)
                    self.mark(f"本机拆解 · {len(steps)} 段")
            if any(s["kind"] in ("follow", "recall") for s in steps[:-1]):
                return "持续跟随请放在任务最后"
            # Planning may normalize a verb phrase to the landmark name. Keep
            # explicit search intent attached to its landmark across the round trip.
            for step in steps:
                if step["kind"] == "go" and re.search(
                    r"(?:寻找|找|搜索|探索|查找|find|explore)[^，。；,;]{0,10}"
                    + re.escape(step["goal"]),
                    self.text,
                    re.I,
                ):
                    step["explore"] = True
            self.j = Journey(steps, None)
            if target and steps[-1]["kind"] in {"go", "return", "revisit"}:
                if target.start() > 0 and len(steps) == 1:
                    return "未拆出重访前的独立步骤，请核对任务"
                goal = f"重访地点 {node} · {names[node][:90]}"
                steps[-1] = dict(kind="revisit", goal=goal)
                self.j.saved[goal] = node
        j = self.j
        self.record("task_graph", nodes=task_graph.graph(j), resume=j.index)
        with c.lock:
            self.check()
            c.steps = j.steps
            c.index = j.index
            j.confirmed = None
        retries = 0
        recheck = None
        while not j.done:
            self.check()
            kind = j.current["kind"]
            ex = self.executive
            if ex.step != j.index:
                if not self.continuation or self.continuation.verified_next != j.index:
                    self.close_continuation()
                self.visual_hint = None
                ex.enter(j.index, j.current)
                self.memory.clear()
                self.block_candidate = None
                self.record("step", goal=j.current["goal"], **ex.context())
                self.mark(
                    f"第 {j.index + 1}/{len(j.steps)} 段 · {ex.mode} · {j.current['goal']}"
                )
            if kind in ("turn", "face"):
                if not self.drive:
                    return "只读预览 · " + j.current["goal"] + "，不下发动作"
                self.tools.call(ex.skill)
                retries, recheck = 0, None
                continue
            if kind == "help":
                return "请补充信息 · " + j.current["goal"]
            if kind == "recall" and not self.person:
                if not c.first:
                    return "本次会话暂无原目标参照"
                self.person = c.first if self.drive else c.first.copy()
                self.search_phase = "A"
            book = ex.branches
            dest = book.returning.node if book.returning else j.destination()
            if self.search_phase == "B":
                dest = self.person["last"]
            self.await_stop()
            if j.current.get("native_instruction") and not j.current.get("dispatched"):
                ex.state = "连续导航"
                skill = self.tree.choose(j.index, route=False, visible=True)
                if not skill:
                    return "连续导航技能不可用"
                self.visual_leg = True
                self.record(
                    "skill_plan",
                    skill=skill,
                    plan=self.tree.board.plan,
                    continuous=True,
                )
                result = self.tree.execute(
                    j.index,
                    lambda name: self.tools.call(name, j.current["native_instruction"]),
                )
                if (
                    self.sent
                    or self.stops
                    or result == "recheck_course"
                    or j.current.get("dispatched")
                ):
                    j.current["dispatched"] = True
                    self.checkpoint()
                    recheck = "连续路线已结束，仅核对末站，不重复先前途经动作"
                else:
                    retries += 1
                    if retries >= 3:
                        return "连续路线未启动，请检查模型与最新画面"
                continue
            if self.stops >= 3 and not recheck:
                recheck = "LightNav 连续 STOP，核验是否确实到达"
            ex.state = "恢复" if recheck else "核验" if j.confirmed else "定位"
            data = self.tools.call("observe_scene", dest, recheck)
            if not data:
                continue
            obs, stamp, jpeg = data
            dest = self.person["last"] if self.search_phase == "B" else j.destination()
            returning = book.returning
            if returning:
                dest = returning.node
            action = obs["action"]
            if (
                kind == "go"
                and self.drive
                and not dest
                and not self.trail.active
                and self.sent
                and self.stops
                and not self.parked_goal()
                and self.goal_estimate.disagrees(
                    (j.index, c.feedback.track.generation, j.current["goal"]),
                    self.hint_pose,
                    obs,
                )
            ):
                self.record(
                    "endpoint_direction_conflict",
                    stamp=stamp,
                    xy=self.goal_estimate.xy,
                    target_x=obs["target_x"],
                )
                self.mark("停车后远处候选与近处地标方位冲突，先找回原目标")
                updated = self.look_from_memory(obs, stamp, jpeg)
                if updated:
                    retries, recheck = 0, updated
                    continue
                return "未找回原地标，已停车，未切换到远处候选"
            if self.parked_goal() and action != "arrived":
                repeated = bool(
                    j.confirmed and self.local_range_stamp == j.confirmed[1]
                )
                j.confirmed = None
                if repeated:
                    return "停车后两帧的目标或位置不一致，本段未完成"
                ex.retries["近处静止核验"] += 1
                if ex.retries["近处静止核验"] >= 2:
                    return "近处仍无法确认原目标，已停车，任务未完成"
                recheck = NEW_VIEW
                self.mark("保留原目标，原地重新采集实况")
                continue
            if action == "ambiguous" and obs.get("distance_turn"):
                # The two observations found the same object off-centre.
                # Keep the parent leg, do not scan away or visit the previous node.
                ex.retries["近景对准"] += 1
                self.reference = jpeg
                self.record(
                    "distance_align",
                    degrees=obs["distance_turn"],
                    target_x=obs["target_x"],
                )
                self.mark("距离判断不一致，先对准当前地标重新取景")
                self.tools.call("turn_relative", obs["distance_turn"])
                retries, recheck = 0, None
                continue
            if action == "ambiguous" and obs.get("distance_conflict") and retries >= 1:
                # A second consistent detection with unresolved range cannot
                # justify a blind scan away from an object or a route restart.
                recheck = self.wait_for_scene(
                    jpeg, "目标仍可见，距离判断不一致，保留当前地标"
                )
                if not recheck:
                    return "未核实当前地标距离，任务未完成"
                retries = 0
                continue
            if returning and action == "blocked":
                recheck = self.wait_for_scene(jpeg, "路口回退通道受阻")
                if recheck:
                    retries = 0
                    continue
                return "路口回退通道受阻，已保留进度"
            if (
                action == "blocked"
                and ex.mode == "Explore"
                and self.drive
                and c.authorized
                and ex.previous
            ):
                j.confirmed = None
                if (
                    not self.block_candidate
                    or self.block_candidate[0] != "dead_end"
                    or stamp <= self.block_candidate[1]
                ):
                    self.block_candidate = ("dead_end", stamp)
                    recheck = "请根据新画面复核是否确实没有剩余的可通行分支。"
                    continue
                self.block_candidate = None
                fork = book.fallback(self.trail.points, ex.previous)
                if not fork or book.recoveries >= 4:
                    updated = self.recover_plan(
                        obs, stamp, jpeg, "探索受阻且暂无已知分支"
                    )
                    if updated:
                        retries, recheck = 0, updated
                        continue
                    recheck = self.wait_for_scene(jpeg, "暂无可验证的探索分支")
                    if recheck:
                        retries = 0
                        continue
                    return "暂无可验证的探索分支，已保留进度"
                with c.lock:
                    self.check()
                    self.remember(*self.frame(), "dead_end")
                    path = self.trail.points[self.trail.points.index(fork) :]
                    if len(path) < 2 or path[-1].pose.distance(ex.previous) > 0.35:
                        return "缺少死路位置记录，任务未完成"
                    book.recoveries += 1
                    book.returning = fork
                    self.trail.active = Guide(path[::-1])
                    self.stops = 0
                    self.sent = False
                    self.memory.clear()
                    self.record("backtrack", node=fork.node, frame=fork.id)
                    self.mark(f"探索遇到死路，沿记录路线返回路口 {fork.node}")
                retries, recheck = 0, None
                continue
            if action == "blocked":
                j.confirmed = None
                edge = (
                    (self.here, self.observed_path[0])
                    if self.here and self.observed_path
                    else None
                )
                if (
                    not edge
                    or obs["match"] != self.here
                    or not self.drive
                    or not c.authorized
                    or not dest
                ):
                    updated = self.look_from_memory(obs, stamp, jpeg)
                    if updated:
                        retries, recheck = 0, updated
                        continue
                    updated = self.recover_plan(obs, stamp, jpeg, "前方受阻")
                    if updated:
                        retries, recheck = 0, updated
                        continue
                    if not ex.recover("通路受阻"):
                        recheck = self.wait_for_scene(
                            jpeg, "通路受阻，未能确认替代路线"
                        )
                        if recheck:
                            retries = 0
                            continue
                        return "通路受阻，未能确认替代路线"
                    recheck = "当前通路受阻。原地复核，若存在可见且可通行的其他方向则重新规划，禁止重复原路。"
                    continue
                if (
                    not self.block_candidate
                    or self.block_candidate[0] != edge
                    or stamp <= self.block_candidate[1]
                ):
                    self.block_candidate = (edge, stamp)
                    recheck = "再次核实当前地点与下一站之间是否确实不能通过。"
                    continue
                with c.lock:
                    self.check()
                    c.db.block(self.site, *edge, self.trail.id)
                    alternate = c.db.path(self.site, self.here, dest)
                    self.record("blocked", edge=edge, alternate=alternate)
                    self.trail.active = None
                    self.hint = c.hint = None
                self.block_candidate = None
                if not alternate:
                    recheck = self.wait_for_scene(jpeg, "通路受阻，无其他已知路线")
                    if recheck:
                        retries = 0
                        continue
                    return "通路受阻，无其他已知路线"
                recheck = "已标注不可通行路段，改走备选路线。核对新的下一站。"
                self.mark("已切换备选路线 · " + " → ".join(map(str, alternate)))
                continue
            self.block_candidate = None
            if (
                action == "align"
                and self.hint
                and self.hint["can_align"]
                and self.drive
            ):
                guide = self.trail.active
                guide.turns += 1
                j.confirmed = None
                self.reference = jpeg
                self.tools.call("turn_relative", self.hint["turn_deg"])
                retries, recheck = 0, None
                continue
            if kind in ("follow", "recall") and self.search_phase != "B":
                if action in ("help", "ambiguous"):
                    return "目标未确定，任务未完成 · " + obs["evidence"]
                self.reference = jpeg
                result = self.tools.call("follow_person", obs, jpeg)
                if result:
                    return result
                continue
            with c.lock:
                self.check()
                match = obs["match"]
                issue = self.observation_issue(obs, dest, stamp, jpeg)
                if (
                    not issue
                    and action == "navigate"
                    and (
                        self.stops >= 3
                        or (
                            self.stops >= 2
                            and obs.get("semantic")
                            and not self.sent
                            and kind == "go"
                        )
                    )
                ):
                    issue = "连续 STOP 后仍未确认到达，需重新定位"
                    retries = 2
                if (
                    not issue
                    and action == "navigate"
                    and dest
                    and not self.trail.active
                    and ex.retries["跨任务定位"] >= 2
                ):
                    prev = self.location_candidate
                    if (not self.here or match and match != self.here) and (
                        not prev
                        or prev[0] != match
                        or stamp <= prev[1]
                        or different(prev[2], jpeg)
                    ):
                        issue = "未能稳定匹配历史地点"
                        retries = 2
                if issue:
                    self.location_candidate = None
                    j.confirmed = None
            if issue and self.parked_goal():
                return "近处核验冲突，已停车，任务未完成 · " + issue
            # Check remembered viewpoints before unconstrained exploration.
            if (
                not issue
                and action == "navigate"
                and kind == "go"
                and obs.get("target_visible") is False
                and not self.trail.active
            ):
                updated = self.recover_view(obs, stamp, jpeg)
                if updated:
                    retries, recheck = 0, updated
                    continue
            # Never hold the controller lock while waiting for a frame, API or motor.
            if issue:
                if (
                    not obs.get("target_visible")
                    or obs.get("corridor_issue")
                    or (
                        action == "navigate" and ex.exit_landmark and not ex.pending_aim
                    )
                ) and (action in ("help", "ambiguous") or retries >= 1):
                    updated = self.recover_view(obs, stamp, jpeg)
                    if updated:
                        retries, recheck = 0, updated
                        continue
                if (
                    (
                        obs.get("semantic")
                        and kind == "go"
                        and not j.confirmed
                        and (not obs.get("target_visible") or "重叠" in issue)
                    )
                    or (
                        self.drive
                        and c.authorized
                        and obs.get("arrival_edge")
                        and not j.confirmed
                    )
                    or retries >= 2
                    or (
                        self.stops
                        and self.sent
                        and action in ("help", "ambiguous")
                        and self.endpoint_checks
                    )
                ):
                    updated = self.recover_plan(obs, stamp, jpeg, issue)
                    if updated:
                        retries, recheck = 0, updated
                        continue
                    if obs.get("arrival_edge") and retries < 2:
                        # No authorized view change was executed. Keep the
                        # established fresh-frame retry path for this case.
                        retries += 1
                        recheck = issue
                        continue
                    recheck = self.wait_for_scene(jpeg, issue)
                    if not recheck:
                        return "自动复核仍不确定，任务未完成 · " + issue
                    retries = 0
                    continue
                retries += 1
                recheck = issue
                self.mark(f"停车自动复核 {retries}/2 · {issue}")
                continue
            with c.lock:
                self.check()
                if (
                    kind == "go"
                    and not returning
                    and action in ("navigate", "arrived")
                    and "target_identity" in obs
                ):
                    if (
                        self.drive
                        and self.hint_pose
                        and obs.get("target_visible")
                        and "target_x" in obs
                        and not obs.get("endpoint")
                    ):
                        ray = (
                            self.site,
                            self.trail.id,
                            j.index,
                            landmark_goal(j.current["goal"]),
                            stamp,
                            self.hint_pose,
                            obs["target_x"],
                        )
                        if c.authorized:
                            c.db.spatial.note(*ray)
                        else:
                            self.pending_rays.append((c.feedback.track.generation, ray))
                    ex.landmark.accept(
                        obs, self.hint_pose, c.feedback.track.generation, jpeg
                    )
                    self.instance_seed = None
                    if (
                        action == "navigate"
                        and obs.get("target_visible")
                        and obs.get("target_consistent")
                        and not self.trail.active
                    ):
                        box = instance.pixel_box(
                            obs.get("target_box"), obs.get("target_x")
                        )
                        if box:
                            self.instance_seed = (
                                j.index,
                                c.feedback.track.generation,
                                box,
                            )
                    if obs.get("endpoint") and obs["action"] == "arrived":
                        # A cropped base still leaves the obstacle alongside us.
                        ex.landmark.arrival_ray = ex.landmark.last_ray
                    if obs.get("target_visible"):
                        self.record(
                            "landmark_lock",
                            identity=ex.landmark.identity,
                            base_y=obs["base_y"],
                            target_x=obs["target_x"],
                            interval=ex.landmark.interval,
                            stamp=stamp,
                        )
                        self.review_ref = ex.landmark.photo
                if (
                    dest
                    and not self.trail.active
                    and action == "navigate"
                    and (not self.here or match and match != self.here)
                ):
                    # Never act on the direction inferred before a route was selected.
                    prev = self.location_candidate
                    self.location_candidate = (match, stamp, jpeg)
                    if (
                        not prev
                        or prev[0] != match
                        or stamp <= prev[1]
                        or different(prev[2], jpeg)
                    ):
                        ex.recover("跨任务定位")
                        recheck = "重新定位当前地点，暂不移动"
                        self.mark(recheck)
                        continue
                    if self.sent and self.here:
                        self.remember(stamp, jpeg, "passage", match)
                    self.here = c.current = match
                    j.start = j.start or match
                    self.sent = False
                    ex.retries.pop("跨任务定位", None)
                    ex.seen_goal = False
                    ex.pending_aim = None
                    self.memory.clear()
                    self.location_candidate = None
                    self.record("localized", node=match)
                    self.checkpoint()
                    retries, recheck = 0, None
                    continue
                self.location_candidate = None
                self.reference = jpeg
                if (
                    action == "navigate"
                    and self.trail.active
                    and match
                    and match != dest
                ):
                    close = any(
                        m.node == match and self.hint_pose.distance(m.pose) <= 0.8
                        for m in self.trail.active.path
                    )
                    if close:
                        self.remember(stamp, jpeg, "passage", match)
                if action == "arrived" and dest and not j.confirmed:
                    if self.search_phase == "B":
                        j.confirmed = (match, stamp)
                        self.mark("等待另一帧核对目击点")
                        continue
                    # Don't commit a return edge or change the route on a single match.
                    j.confirm(match, stamp)
                    self.mark("等待另一帧独立核验")
                    continue
                if action == "arrived" and returning:
                    self.trail.rejoin(returning, self.hint_pose)
                    self.here = c.current = returning.node
                    self.record("rejoin", node=returning.node, frame=returning.id)
                    book.forks = [f for f in book.forks if f.mark in self.trail.points]
                    book.returning = None
                    j.confirmed = None
                    c.hint = self.hint = None
                    self.sent = False
                    self.stops = ex.alignments = 0
                    self.memory.clear()
                    self.mark("已回到路口，继续原搜索任务")
                    retries, recheck = 0, None
                    continue
                if action == "arrived" and kind == "go":
                    if (
                        not j.confirmed
                        and obs.get("scale_confirmed")
                        and self.sent
                        and not match
                    ):
                        # First view is provisional. Do not create a node or link
                        # until the next independent observation agrees.
                        j.confirmed = (None, stamp)
                        self.mark("等待新画面独立确认目标身份")
                        continue
                    if j.confirmed and not match:
                        # Two independent arrivals at a stable stop; no historical ID required.
                        match = j.confirmed[0]
                        self.mark("两帧均已到达，沿用本次停车点")
                    elif (
                        self.sent or self.departed_after_scan()
                    ) and match == self.here:
                        # A broad landmark may still look familiar after approaching it.
                        # Preserve the departure photo and the route back to it.
                        match = 0
                match = boundary.arrived_node(action, match, dest, self.trail.active)
                if match:
                    if self.sent and self.here and not self.trail.active:
                        c.db.link(self.site, self.here, match)
                    self.here = match
                elif not self.here or (
                    (
                        self.sent
                        or (
                            action == "arrived"
                            and kind == "go"
                            and self.departed_after_scan()
                        )
                    )
                    and not self.trail.active
                    and not dest
                ):
                    self.here = c.db.save(self.site, obs["scene"], jpeg, self.here)
                    if (
                        j.confirmed
                        and j.confirmed[0] is None
                        and obs.get("scale_confirmed")
                    ):
                        j.confirmed = (self.here, j.confirmed[1])
                if not j.start:
                    j.start = self.here
                    self.checkpoint()
                c.current = self.here
                self.sent = False
                if self.search_phase == "B" and match == dest:
                    retries, recheck = 0, None
                    self.stops = 0
                    j.confirmed = None
                    self.search_phase = "near"
                    self.sweeps = 0
                    continue
                if action == "arrived" and self.search_phase != "B":
                    if j.confirmed:
                        self.remember(*self.frame(), "place", self.here)
                    if j.confirm(self.here, stamp):
                        retries, recheck = 0, None
                        if kind == "go":
                            label = ex.landmark.arrival_label or ex.landmark.goal_en
                            if label:
                                j.descriptions[self.here] = label
                            c.db.label(
                                self.site,
                                self.here,
                                landmark_goal(j.steps[j.index - 1]["goal"]),
                            )
                        self.stops = 0
                        self.record(
                            "verified",
                            task_kind=kind,
                            node=self.here,
                            goal=j.steps[j.index - 1]["goal"],
                            completed=j.index,
                        )
                        c.index = j.index
                        self.checkpoint()
                        leg = self.continuation
                        if (
                            kind == "go"
                            and not j.done
                            and j.current["kind"] == "go"
                            and leg
                            and leg.key[0] == j.index - 1
                            and leg.key[2] == "go"
                            and leg.nav
                            and leg.nav.alive
                            and c.authorized
                        ):
                            leg.verified_next = j.index
                        self.mark("双帧核验通过 · " + j.steps[j.index - 1]["goal"])
                    else:
                        self.mark("等待另一帧独立核验")
                    continue
                j.confirmed = None
                if action != "navigate":
                    return "未能确认下一段路线"
                if (
                    self.drive
                    and ex.mode == "Explore"
                    and not returning
                    and ex.previous
                    and "aim_x" in obs
                    and not obs["target_visible"]
                ):
                    self.waiting_fork = (
                        self.here,
                        ex.previous,
                        [obs["aim_x"], *obs.get("branches", [])],
                    )
                else:
                    self.waiting_fork = None
                retries, recheck = 0, None
            self.visual_leg = kind in ("go", "revisit") and "aim_x" in obs
            if (
                self.drive
                and self.visual_leg
                and kind == "go"
                and obs.get("semantic")
                and j.previous_place is not None
                and ex.exit_landmark
                and not self.trail.active
                and not ex.translation_requested
                and not ex.alignments
            ):
                generation = c.feedback.track.generation
                old = ex.exit_bearing(self.hint_pose, generation)
                hint = self.map_hint(self.hint_pose, generation) or {}
                angle = departure_angle(obs, old, hint.get("bearing_deg"))
                if angle:
                    ex.alignments += 1
                    ex.state = "对准下一站"
                    self.record(
                        "departure_align",
                        degrees=angle,
                        aim_x=obs["aim_x"],
                        target_x=obs.get("target_x"),
                        map_deg=hint.get("bearing_deg"),
                        previous_deg=round(math.degrees(old), 1),
                    )
                    self.mark("换站先对准可见目标，停稳后启动本段导航")
                    self.tools.call("turn_relative", angle)
                    continue
            if self.visual_leg and not obs.get("semantic"):
                angle = approach_angle(obs["aim_x"])
                # At a station change the preceding object may still occupy
                # the first step of an otherwise open arc. Face the exit first.
                leaving = (
                    kind == "go"
                    and j.previous_place is not None
                    and (ex.exit_landmark is not None or not ex.translation_requested)
                )
                if angle and (
                    leaving
                    or abs(angle) >= 18
                    or not obs.get("target_visible")
                    or self.trail.active
                ):
                    if not self.drive:
                        return f"只读预览 · 需先原地{'左' if angle > 0 else '右'}转约 {abs(angle)}° 再观察，未下发动作"
                    if ex.alignments >= 2:
                        recheck = self.wait_for_scene(jpeg, "未能对准地标通路")
                        if recheck:
                            retries = 0
                            continue
                        return "未能对准地标通路，任务未完成"
                    ex.alignments += 1
                    ex.state = "对准通路"
                    if leaving:
                        self.record(
                            "departure_align",
                            degrees=angle,
                            aim_x=obs["aim_x"],
                            target_x=obs.get("target_x"),
                        )
                        self.mark("换站先原地对准通路，停稳后重新看图")
                    self.tools.call("turn_relative", angle)
                    continue
            ex.state = "执行"
            self.final_origin = None
            if (
                self.drive
                and kind == "revisit"
                and dest
                and self.trail.active
                and self.hint_pose
                and not self.search_phase
                and not returning
            ):
                specific = boundary.final_instruction(
                    self.hint, dest, obs, j.descriptions.get(dest)
                )
                if specific:
                    obs = dict(obs, instruction=specific)
                    self.final_origin = self.hint_pose
                    self.record("bound_approach", node=dest, instruction=specific)
            skill = self.tree.choose(
                j.index,
                route=bool(dest or self.trail.active),
                visible=ex.mode != "Explore" and obs.get("target_visible") is not False,
            )
            if not skill:
                return "没有满足前置条件的导航技能"
            self.record("skill_plan", skill=skill, plan=self.tree.board.plan)
            if obs.get("distance_approach"):
                ex.retries["近景接近"] += 1
                self.record(
                    "distance_approach", target_x=obs["target_x"], box=obs["target_box"]
                )
                self.mark("当前地标居中，仍有间隔，交给 LightNav 接近")
            self.prepare_approach(obs)
            result = self.tree.execute(
                j.index, lambda name: self.tools.call(name, obs["instruction"])
            )
            if self.final_origin and self.final_rechecks.get(j.index, 0) >= 2:
                return "重访末段连续偏离绑定目标，已停车保留进度"
            if self.approach_due:
                self.approach_due = False
                self.observe_approach()
                retries, recheck = 0, NEW_VIEW
                continue
            if self.route_failure():
                result = "recheck_course"
            if self.sent:
                ex.alignments = 0
            if self.drive and self.sent and self.short_forward():
                return "单段前进已结束，已请求停车，请核对底盘反馈"
            if result == "recheck_course":
                reason = (
                    "偏离栅格路径"
                    if self.grid_deviation
                    else "转向后平移进展不足"
                    if self.rotated
                    else "当前轨迹未能继续执行"
                )
                if self.exit_conflict:
                    reason = "离站轨迹指向近处上一站"
                self.await_stop()
                if self.check_stalled_endpoint():
                    recheck = (
                        "已停车，先核对锁定地标是否就在身旁或部分出画，不能改去同类物。"
                    )
                    self.mark(recheck)
                    continue
                updated = self.recover_plan({}, *self.frame(), reason)
                if updated:
                    retries, recheck = 0, updated
                    continue
                if self.route_exhausted:
                    return "当前路线无有效绕行，已停车并保留任务进度"
                if not ex.recover("轨迹冲突"):
                    recheck = self.wait_for_scene(self.frame()[1], reason)
                    if recheck:
                        retries = 0
                        continue
                    return reason + "，任务未完成"
                recheck = (
                    reason
                    + "。先看是否已在地标附近，附近不必贴近或绕过，留有转身空间即可。未到达时根据新图选择不同的短程可见停点，避免重复同一指令。"
                )
                if self.exit_conflict:
                    recheck = "离站轨迹指向上一站，重新核对近处遮挡及侧面通道，优先对准开阔地面，不得更换目标。"
                elif ex.landmark.photo:
                    recheck = "轨迹冲突，核对本段锁定目标是否已在身旁或已走过。不得更换地标，丢失时停车。"
                self.mark("停车自动复核 · " + recheck)
            else:
                if self.sent:
                    ex.retries.pop("轨迹冲突", None)
        if self.drive and j.steps[-1]["kind"] == "face":
            if j.steps[-1].get("initial"):
                return "各段已完成 · 已核对出发航向并停稳"
            return "各段已完成 · 已按地标估计方位核对末段航向并停稳"
        if self.drive and any(step["kind"] == "turn" for step in j.steps):
            return "各段已完成 · 转向已通过航向与停车核验"
        return "各段已通过视觉核验" if self.drive else "各段观察已核验 · 预览无运动"

    def store_sightings(self, sights, ctx, pose, generation, stamp, jpeg, sample=None):
        c = self.c
        for sight in sights:
            i, x = sight["step"], sight["image_x"]
            if not any(future["step"] == i for future in ctx.get("upcoming", [])):
                continue
            self.executive.note(i, x, pose, jpeg, generation)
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

    def map_hint(self, pose, generation):
        if (
            not self.drive
            or not pose
            or self.trail.generation not in (None, generation)
            or self.j.current["kind"] != "go"
        ):
            return None
        hint = self.c.db.spatial.hint(
            self.site,
            self.trail.id,
            self.j.index,
            landmark_goal(self.j.current["goal"]),
            pose,
        )
        if not hint:
            hint = self.c.db.store.hint(
                self.site, self.trail.id, self.j.current["goal"], pose
            )
        self.goal_estimate.observe(
            (self.j.index, generation, self.j.current["goal"]), hint
        )
        return hint

    def approach_view(self, pose, generation):
        hint = self.map_hint(pose, generation)
        if (
            not hint
            or not hint.get("observer")
            or self.view_steps.get(self.j.index, 0) >= 2
        ):
            return None
        guide = viewpoint(self.trail.points, pose, hint["observer"])
        if not guide and self.sfm_refs and hint.get("source") == "aligned":
            point = self.c.db.spatial.next_viewpoint(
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

    def parked_goal(self):
        return (
            self.j is not None
            and self.park_check is not None
            and self.park_check[0] == self.j.index
        )

    def park_goal(self, source):
        # Latch before awaiting inference, including across an operator pause.
        with self.c.lock:
            self.check()
            self.park_check = (self.j.index, self.c.feedback.track.generation)
            self.park_scale = source == "visual_growth"
            self.park_box = source == "box_flow"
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
        if self.watch_visual and self.edge_watch and not self.route_hit and self.sent:
            with self.c.lock:
                self.check()
                track = self.c.feedback.track
                generation = track.generation
                self.trail.bind(generation)
                pose = paired_pose(track, stamp)
            ray = self.edge_watch.update(stamp, jpeg, pose)
            if ray is not None:
                return self.request_target_view(stamp, generation, pose, ray, "edge")
        if (
            not self.watch_visual
            or not (self.growth or self.box_flow)
            or self.route_hit
        ):
            return False

        # CPU only, outside the control lock. One archived input per prediction.
        def turn_shift(tracker):
            return instance.turn_shift(
                self.approach_frames,
                self.j.index,
                self.trail.generation,
                tracker.stamp,
                stamp,
            )

        tracking = self.growth and not self.growth.lost
        hit = tracking and self.growth.update(
            stamp, jpeg, shift=turn_shift(self.growth)
        )
        if tracking and self.growth.lost:
            self.record(
                "growth_lost",
                stamp=stamp,
                component=self.growth.last,
                frames=self.growth.count,
            )
            if (
                self.sent
                and not self.approach_watch
                and self.j.index not in self.approach_checks
                and (not self.box_flow or self.box_flow.lost)
            ):
                bearing_hint = self.growth.lost_bearing(
                    self.approach_frames,
                    self.j.index,
                    self.trail.generation,
                    stamp,
                    self.growth_origin,
                )
                if bearing_hint:
                    return self.request_target_view(
                        stamp, self.trail.generation, *bearing_hint, "lost"
                    )
        source = "visual_edge" if hit and self.growth.edge else "visual_growth"
        if self.box_flow:
            was_tracking = not self.box_flow.lost
            shift = turn_shift(self.box_flow)
            center = self.box_flow.update(stamp, jpeg, shift=shift)
            if was_tracking and self.box_flow.lost:
                self.record(
                    "box_lost",
                    stamp=stamp,
                    box=self.box_flow.box.tolist(),
                    frames=self.box_flow.count,
                    shift=shift,
                )
            if center is not None:
                if self.box_flow.count >= 3:
                    self.aim_pixel = center
                if self.box_flow.near and not hit:
                    hit, source = True, "box_flow"
            elif self.box_flow.review_on_loss and not hit:
                hit, source = True, "box_loss"
        elif (
            self.growth
            and not self.growth.lost
            and self.growth.strong
            and self.growth.count >= 3
        ):
            self.aim_pixel = self.growth.last[0]
        if hit and self.sent:
            with self.c.lock:
                self.check()
                if not self.route_hit:
                    self.park_goal(source)
                    if source in ("box_flow", "box_loss"):
                        self.record(
                            "box_expansion",
                            stamp=stamp,
                            box=self.box_flow.box.tolist(),
                            source=source,
                        )
                        return True
                    self.record(
                        "goal_expansion",
                        stamp=stamp,
                        seed=self.growth.seed,
                        component=self.growth.last,
                        edge=self.growth.edge,
                        rapid_expansion=self.growth.rapid_expansion,
                        frames=self.growth.count,
                    )
            return True
        return False

    def prepare_approach(self, obs):
        self.edge_watch = self.edge_view = None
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
            and obs.get("target_visible")
            and obs.get("target_consistent")
            and self.hint_pose
            and not self.short_forward()
            and not obs.get("instruction", "")
            .lower()
            .startswith(("walk through ", "walk into ", "walk along "))
        ):
            return
        with self.c.lock:
            self.check()
            generation = self.c.feedback.track.generation
            if not self.c.authorized:
                # The first skill opens LightNav before the operator confirms.
                # Defer the same observation, never a prediction or a command.
                self.pending_approach = (self.j.index, generation, self.reference, obs)
                return
            if self.trail.generation not in (None, generation):
                return
            self.trail.bind(generation)
            maps = self.pivot_maps | self.direct_maps
            if self.j.index not in self.approach_checks:
                self.approach_watch = route_memory.approach(
                    self.c.db.db,
                    self.site,
                    self.j.current["goal"],
                    self.hint_pose,
                    obs.get("target_x"),
                    maps,
                )
                if not self.approach_watch:
                    self.approach_watch = self.goal_estimate.watch(
                        (self.j.index, self.trail.generation, self.j.current["goal"]),
                        self.hint_pose,
                        obs.get("target_x"),
                    )
            elif self.executive.landmark.identity:
                self.approach_watch = self.goal_estimate.final_watch(
                    (self.j.index, generation, self.j.current["goal"]),
                    self.hint_pose,
                    obs,
                )
            if self.approach_watch:
                self.record(
                    "approach_watch",
                    final_budget=self.approach_watch.final_budget,
                    xy=self.approach_watch.xy,
                    origin=vars(self.hint_pose),
                    review_only=self.approach_watch.review_only,
                )

        if self.reference and self.executive.landmark.identity:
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
                    self.pending_rgb.append((self.site, self.trail.id, stamp, seed))
            self.box_flow = instance.BoxFlow.start(seed, obs)
            if self.box_flow:
                self.growth_origin = self.hint_pose
                self.record("box_watch", box=self.box_flow.box.tolist())
            self.growth = instance.Growth.start(
                seed, obs.get("target_x"), obs.get("base_y")
            )
            if self.growth:
                self.growth_origin = self.hint_pose
                self.record(
                    "growth_watch", seed=self.growth.seed, origin=vars(self.hint_pose)
                )
            elif (
                not self.box_flow
                and not self.approach_watch
                and self.j.index not in self.approach_checks
                and not obs.get("base_y")
                and obs.get("proximity") == "distant"
            ):
                self.edge_watch = instance.EdgeWatch.start(
                    seed, obs.get("target_x"), self.hint_pose
                )
                if self.edge_watch:
                    self.record(
                        "edge_watch",
                        seed=self.edge_watch.seed,
                        origin=vars(self.hint_pose),
                    )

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
            if self.parked_goal():
                self.j.confirmed = None
                self.reference = image
                self.hint_pose = pose
                return
            if not self.c.authorized or not pose:
                return
            if edge:
                index, generation, last, ray = edge
                if (
                    index != self.j.index
                    or generation != track.generation
                    or last.distance(pose) > 0.35
                    or abs(math.remainder(last.yaw - pose.yaw, math.tau))
                    > math.radians(15)
                    or not track.view(time.monotonic())["still"]
                ):
                    return
                angle = round(math.degrees(math.remainder(ray - pose.yaw, math.tau)))
                turn = 10 <= abs(angle) <= 35
                self.record("edge_view", pose=vars(pose), degrees=angle, turn=turn)
            elif watch:
                angle = round(math.degrees(watch.angle(pose)))
                turn = watch.distance(pose) > 1 and 25 <= abs(angle) <= 110
                self.record(
                    "approach_review", xy=watch.xy, pose=vars(pose), degrees=angle
                )
            else:
                return
            self.j.confirmed = None
            self.reference = image
            self.hint_pose = pose
        if turn:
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
            edge = (self.j.index, guide.path[guide.target].id)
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
                self.j.confirmed = self.c.hint = self.hint = None
                self.record(
                    "route_reorient",
                    retarget_home=retarget,
                    frame=edge[1],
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
            self.route_miss = None
            self.route_hit = self.grid_deviation = False
            self.j.confirmed = self.hint = self.c.hint = None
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
            fresh, image = self.frame_after(stamp)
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
            previous = [
                (p, name) for step, p, name in self.replans if step == self.j.index
            ]
            if any(name == "restart_leg" for _, name in previous):
                return False
            tried = {name for p, name in previous if p.distance(pose) < 0.55}
            guide = retreat_edge(self.trail.points, pose)
            if guide and self.closed_return():
                guide = None
            options = [
                name
                for name in ("scan_left", "scan_right", "retreat")
                if name not in tried and (name != "retreat" or guide)
            ]
            # A rejected departure is not evidence that the past leg should
            # be retraced. Never replace it with a U-turn or the opposite scan.
            previous_ray = ex.exit_bearing(pose, generation)
            conflict = self.exit_conflict and previous_ray is not None
            if conflict and (len(previous) >= 3 or not options):
                return False
            if len(previous) >= 3 or not options:
                # Only use the recorded prefix of this leg in the same epoch.
                entry = self.j.previous_place if self.j.index else self.j.start
                guide = self.trail.guide(entry) if entry else None
                if (
                    not guide
                    or self.trail.generation != generation
                    or guide.path[0].pose.distance(pose) > 0.45
                    or guide.path[-1].pose.distance(pose) < 0.75
                    or c.db.spatial.closed(
                        self.site, [m.node for m in guide.path if m.node]
                    )
                ):
                    self.record(
                        "replan_exhausted",
                        reason="没有连续的本段回退路线",
                        goal=self.j.current["goal"],
                    )
                    return False
                options = ["restart_leg"]
            baseline = next(
                (
                    p.yaw
                    for p, name in previous
                    if p.distance(pose) < 0.55 and name.startswith("scan_")
                ),
                pose.yaw,
            )
            hint = self.map_hint(pose, generation) or {}
            # Positive yaw is left. Prefer the remembered target, otherwise
            # face away from the last close landmark. Only retrace measured travel.
            bearing = hint.get("bearing_deg") or 0
            branch = None
            if (
                ex.mode == "Explore"
                and not hint
                and not obs.get("target_visible")
                and not obs.get("arrival_edge")
            ):
                branch = ex.branches.next_yaw(pose)
                if branch is not None:
                    bearing = math.degrees(math.remainder(branch - pose.yaw, math.tau))
            if abs(bearing) < 10 and previous_ray is not None:
                bearing = -1 if previous_ray >= 0 else 1
            first = "scan_right" if bearing < 0 else "scan_left"
            second = "scan_left" if bearing < 0 else "scan_right"
            edge = obs.get("arrival_edge")
            if edge in options:
                # The edge is relative to this exposure, not an earlier scan origin.
                baseline = pose.yaw
                first, second = (
                    edge,
                    "scan_left" if edge == "scan_right" else "scan_right",
                )
            order = [first, second, "retreat"]
            if (
                guide
                and not edge
                and ("轨迹" in reason or "受阻" in reason or "重叠" in reason)
                and ex.mode != "Explore"
            ):
                order = ["retreat", first, second]
            if conflict:
                side = -1 if previous_ray >= 0 else 1
                target = hint.get("bearing_deg") or 0
                # Near the optical axis the previous station's sign is unstable.
                # Use the new station solely to pick a stationary observation.
                if (
                    abs(previous_ray) < math.radians(5)
                    and ex.landmark.last_ray
                    and not tried
                ):
                    origin, ray, epoch = ex.landmark.last_ray
                    look = math.degrees(math.remainder(ray - pose.yaw, math.tau))
                    if (
                        epoch == generation
                        and origin.distance(pose) <= 0.10
                        and 12 <= abs(look) <= 35
                        and abs(look - math.degrees(previous_ray)) > 10
                        and (abs(target) < 10 or abs(target - look) <= 15)
                    ):
                        side = -1 if look < 0 else 1
                        target = look
                strategy = "scan_right" if side < 0 else "scan_left"
                if strategy not in options:
                    return False
                delta = target if 10 <= target * side <= 35 else side * 20
                baseline = pose.yaw + math.radians(delta - side * 35)
                branch = None
            else:
                strategy = self.tree.choose(
                    self.j.index, recovery=[*order, "restart_leg"], allowed=options
                )
                if not strategy:
                    return False
            if branch is not None and 12 <= abs(bearing) <= 80 and strategy == first:
                # Reuse the bounded turn skill, only changing the observation yaw.
                baseline = branch - math.radians(35 if first == "scan_left" else -35)
                self.record(
                    "explore_view",
                    degrees=round(bearing),
                    remaining=ex.branches.remaining,
                )
            elif (
                not conflict
                and not edge
                and not tried
                and strategy == first
                and not obs.get("target_visible")
                and hint.get("xy")
                and hint.get("inliers", 0) >= 2
                and (
                    hint.get("source") == "local"
                    or (hint.get("source") == "aligned" and self.sfm_refs)
                )
                and 12 <= abs(bearing) <= 55
            ):
                # Centre the target in one observation. Keep the other side
                # independent if the first attempt fails without moving.
                baseline = pose.yaw + math.radians(
                    bearing - (35 if first == "scan_left" else -35)
                )
                self.record("map_scan", degrees=bearing, inliers=hint["inliers"])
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
        recovery = Recovery(self, generation, pose, reason, scan_yaw=baseline)
        self.sample_image(t, image, "vlnce")
        now = recovery.current()
        if (
            not now
            or now.distance(pose) > 0.10
            or abs(math.remainder(now.yaw - pose.yaw, math.tau)) > math.radians(5)
            or strategy not in options
        ):
            return False
        with c.lock:
            self.check()
            self.replans.append((self.j.index, pose, strategy))
            ex.retries["重规划"] += 1
            ex.replan = dict(reason=reason, action=LABELS[strategy], result="进行中")
            self.record(
                "replan",
                goal=self.j.current["goal"],
                strategy=strategy,
                reason=reason,
                options=options,
            )
        success = False
        try:
            if conflict:
                if (
                    self.tree.choose(self.j.index, recovery=[strategy], allowed=options)
                    != strategy
                ):
                    return False
            success = self.tree.execute(
                self.j.index, lambda name: self.tools.call(name, recovery, guide)
            )
            if success and strategy == "restart_leg":
                with c.lock:
                    self.check()
                    self.stops = ex.look_attempts = 0
                    ex.look_origin = None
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
                self.outcomes.append((self.j.index, outcome))
                self.record("replan_result", **outcome)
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
        return self.tools.call("move_to_view", guide, pose, generation, stamp, jpeg)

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
            self.hint = c.hint = guide.hint(now)
            self.hint_pose = now
        try:
            self.close_continuation()
            self.segment(
                "vlnce",
                "Move a short distance toward the nearby open floor ahead and stop.",
            )
        finally:
            with c.lock:
                self.trail.active = self.hint = None
                if c.valid(self.v):
                    c.hint = None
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
        local = self.executive.look_direction(pose, generation)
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
            # Use an explicit egocentric search sector only at handoff. A
            # relation such as "the chair to the right of the door" is not
            # a direction from the robot. Never infer a translation here.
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
                sector = re.match(
                    r"^(?:请|再|然后|前往|走到|找到|寻找|靠近|到达|移动到|走向|去往|去)*([左右])前方",
                    self.j.current["goal"].strip(),
                )
                if (
                    sector
                    and epoch == generation
                    and pose.distance(start) < 0.15
                    and abs(math.remainder(pose.yaw - start.yaw, math.tau))
                    < math.radians(8)
                ):
                    return (35 if sector[1] == "左" else -35), "instruction"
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
            candidate = self.look_direction(pose, generation)
            if not candidate or ex.look_attempts >= 2:
                return False
            if (
                ex.look_origin
                and ex.look_origin.distance(pose) < 0.35
                and abs(math.remainder(pose.yaw - ex.look_origin.yaw, math.tau))
                < math.radians(10)
            ):
                return False
            angle, source = candidate
        fresh_stamp, fresh = self.frame_after(stamp)
        if different(jpeg, fresh):
            return False
        with c.lock:
            self.check()
            now_pose = paired_pose(c.feedback.track, fresh_stamp)
            if not pose or not now_pose:
                return False
            latest = self.look_direction(now_pose, generation)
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
            ex.look_attempts += 1
            ex.look_origin = now_pose
            self.hint_pose = now_pose
            self.reference = fresh
            c.pred = None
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
            return False
        with c.lock:
            self.check()
            if (
                not ex.inspection_start
                or ex.inspection_start[0].distance(now_pose) > 0.25
            ):
                ex.inspection_start = (now_pose, generation)
            self.record("look_turn", source=source, degrees=angle)
            self.mark(f"已按{basis}转向观察 · 停稳重新定位当前目标")
        return NEW_VIEW

    def wait_for_scene(self, jpeg, reason):
        """Park, keep the same goal and wait locally for a stable new view."""
        c, ex = self.c, self.executive
        if not self.drive:
            return None
        self.close_continuation()
        self.await_stop()
        with c.lock:
            self.check()
            self.j.confirmed = self.location_candidate = ex.pending_aim = None
            ex.landmark.independent = False
            ex.state = "等待画面变化"
            self.record("scene_wait", reason=reason)
            if not c.authorized or not c.motor:
                c.paused_run, c.paused = self, True
                return None
            self.checkpoint()
            self.flush()
            c.pred = None
            self.mark("任务保留 · 停车观察，画面变化后自动复核 · " + reason)
        previous = None
        while True:
            self.check()
            time.sleep(0.25)
            stamp, current = self.frame()
            if not different(jpeg, current):
                previous = None
                continue
            if previous and stamp > previous[0] and not different(previous[1], current):
                with c.lock:
                    self.check()
                    self.record("scene_changed", stamp=stamp)
                    ex.retries.pop("通路受阻", None)
                    ex.retries.pop("跨任务定位", None)
                    ex.retries.pop("轨迹冲突", None)
                    ex.alignments = self.stops = 0
                    ex.look_origin = None
                    self.block_candidate = None
                    self.memory.clear()
                    self.mark("检测到新画面 · 重新核对当前目标与替代路线")
                return NEW_VIEW
            previous = (stamp, current)

    def save_fork(self, stamp, jpeg):
        if self.waiting_fork and self.drive and self.c.authorized:
            node, pose, xs = self.waiting_fork
            self.waiting_fork = None
            self.remember(stamp, jpeg, "branch", node)
            if not self.trail.points:
                return
            last = self.trail.points[-1]
            if last.node == node and last.pose.distance(pose) < 0.25:
                self.executive.branches.observe(last, xs, pose)
                self.record("branch", node=node, frame=last.id, directions=xs)

    def initial_delta(self, yaw, generation):
        if generation != self.trail.generation:
            raise RuntimeError("里程参考系已变化，未确认初始朝向")
        ref = self.j.current.get("source_run")
        home = self.j.current.get("home", self.j.start)
        if ref and ref != self.trail.id:
            db = self.c.db.db
            transform = transforms(db, self.site, self.trail.id).get(ref)
            row = db.execute(
                "select yaw,node from route_frames where site=? and run=? order by id limit 1",
                (self.site, ref),
            ).fetchone()
            if not transform or not row or row[1] != home:
                raise RuntimeError("原起点朝向尚未与当前地图配准")
            target = row[0] + transform.yaw
        else:
            if not home or not self.trail.points or self.trail.points[0].node != home:
                raise RuntimeError("缺少出发航向记录")
            target = self.trail.points[0].pose.yaw
        return math.degrees(math.remainder(target - yaw, math.tau))

    def facing_target(self, pose, generation):
        j = self.j
        key = landmark_goal(j.current["target"])
        node = j.saved.get(key)
        if not node or self.trail.generation != generation:
            raise RuntimeError("缺少同一里程系内的目标记录，最终朝向未完成")
        mark = next((m for m in reversed(self.trail.points) if m.node == node), None)
        if mark:
            xy = [mark.pose.x, mark.pose.y]
            source = "visit"
        else:
            ref = j.current.get("source_run")
            db = self.c.db.db
            transform = (
                transforms(db, self.site, self.trail.id).get(ref) if ref else None
            )
            row = (
                db.execute(
                    "SELECT x,y FROM route_frames WHERE site=? AND run=? AND node=? AND event='place' ORDER BY id DESC LIMIT 1",
                    (self.site, ref, node),
                ).fetchone()
                if transform
                else None
            )
            if not row:
                raise RuntimeError("未能定位已访问的地标，最终朝向未完成")
            xy = transform.point(*row)
            source = "registered_visit"
        idx = next(
            (
                i
                for i, s in enumerate(j.steps[: j.index])
                if s["kind"] == "go" and s["goal"] == j.current["target"]
            ),
            None,
        )
        if idx is not None:
            hint = self.c.db.spatial.hint(self.site, self.trail.id, idx, key, pose)
            if (
                hint
                and hint["source"] == "local"
                and hint.get("xy")
                and math.dist(hint["xy"], xy) < 2.0
            ):
                xy = hint["xy"]
                source = "rays"
        delta = self.face_delta(pose, xy)
        self.record("face_plan", node=node, xy=xy, source=source, degrees=delta)
        return xy, delta

    @staticmethod
    def face_delta(pose, xy):
        dx, dy = xy[0] - pose.x, xy[1] - pose.y
        if math.hypot(dx, dy) < 0.35:
            raise RuntimeError("地标方位过近无法确定，最终朝向未完成")
        return math.degrees(math.remainder(math.atan2(dy, dx) - pose.yaw, math.tau))

    def execute_turn(self, alignment=None):
        self.close_continuation()
        c, j = self.c, self.j
        self.await_stop()
        facing = alignment is None and j.current["kind"] == "face"
        initial = facing and j.current.get("initial")
        goal = (
            j.current["goal"]
            if alignment is None
            else f"对准通路原地{'左' if alignment > 0 else '右'}转 {abs(alignment)}°"
        )
        with c.lock:
            self.check()
            c.local, c.pred = goal, None
        self.wait_authorization()
        stamp, before = self.frame()
        with c.lock:
            self.check()
            track = c.feedback.track
            now = time.monotonic()
            c.feedback.guard(now)
            if not track.ready(now):
                raise RuntimeError("转向前底盘未停稳")
            if facing:
                if initial:
                    delta = self.initial_delta(track.rows[-1]["yaw"], track.generation)
                    self.record(
                        "face_plan",
                        node=j.current.get("home", j.start),
                        source="initial",
                        degrees=delta,
                    )
                else:
                    xy, delta = self.facing_target(
                        Pose.from_row(track.rows[-1]), track.generation
                    )
                self.turn = Turn(
                    delta if abs(delta) > 3 else 0,
                    track.rows[-1]["yaw"],
                    track.generation,
                )
            if not self.turn:
                if alignment is not None:
                    if self.reference and different(self.reference, before):
                        self.mark("实况已变化，重新核对转向")
                        return
                    row = track.rows[-1]
                    old = self.hint_pose
                    if math.hypot(row["x"] - old.x, row["y"] - old.y) > 0.15 or abs(
                        math.remainder(row["yaw"] - old.yaw, 2 * math.pi)
                    ) > math.radians(8):
                        self.mark("姿态已变化，重新核对返程方向")
                        return
                self.turn = Turn(
                    j.current["degrees"] if alignment is None else alignment,
                    track.rows[-1]["yaw"],
                    track.generation,
                )
            if self.turn.generation != track.generation:
                raise RuntimeError("航向反馈已重置，无法继续转向")
            if not j.start and len(j.steps) > 1:
                j.start = self.here = c.current = c.db.save(
                    self.site, "转向前起点", before
                )
            self.remember(
                stamp, before, "corner", self.here if alignment is None else None
            )
            self.save_fork(stamp, before)
            self.mark(goal + " · 仅角速度")
        turn = self.turn
        started = last_progress = now
        best = abs(turn.actual)
        try:
            while turn.degrees:
                stamp, _ = self.frame()
                with c.lock:
                    self.check()
                    now = time.monotonic()
                    c.feedback.guard(now)
                    rate = turn.update(track.rows[-1]["yaw"])
                    if not rate:
                        break
                    if abs(turn.actual) > best + 1:
                        best, last_progress = abs(turn.actual), now
                    if now - last_progress > 1.2 or now - started > 10:
                        raise RuntimeError("转向无进展或超时")
                    self.emit([0, 0, rate], stamp)
                    # Keep signed requests alongside yaw observations for field diagnosis.
                    track.record.setdefault("turn_commands", []).append([now, rate])
                time.sleep(0.05)
        finally:
            self.brake()
        self.await_stop()
        with c.lock:
            self.check()
            now = time.monotonic()
            c.feedback.guard(now)
            turn.update(track.rows[-1]["yaw"])
            self.mark(f"转向核验 · 目标 {turn.degrees:+g}°，实测 {turn.actual:+.1f}°")
            if track.generation != turn.generation:
                raise RuntimeError("转向期间里程重置，任务未完成")
            if facing:
                error = (
                    self.initial_delta(track.rows[-1]["yaw"], track.generation)
                    if initial
                    else self.face_delta(Pose.from_row(track.rows[-1]), xy)
                )
                if not track.ready(now) or abs(error) > 8:
                    raise RuntimeError("末段朝向或停车未确认，任务未完成")
                self.record("face_verified", error_deg=error, actual=turn.actual)
            elif not track.ready(now) or abs(turn.actual - turn.degrees) > min(
                8, abs(turn.degrees) * 0.25
            ):
                raise RuntimeError("转角或停车未确认，未开始下一段")
            self.turn = None
            self.sent = False
            self.stops = 0
            self.memory.clear()
            self.reference = None
            j.confirmed = None
            self.remember(*self.frame(), "turn")
            if alignment is None:
                j.index += 1
                c.index = j.index
                self.checkpoint()
            self.mark("转向完成并停稳 · " + goal)
            return True

    def short_forward(self):
        return bool(
            len(self.j.steps) == 1
            and not self.j.current.get("native_instruction")
            and self.j.current["kind"] == "go"
            and re.search(
                r"(直行|向前|往前|前进|直走).{0,8}(一小段|一段|几步|一点|短距离)",
                self.text,
            )
            and re.search(r"停(下|住|车|止)", self.text)
        )

    def check_stalled_endpoint(self):
        # A progress stop is also a segment boundary. Inspect before changing the view.
        lock = self.executive.landmark
        if not (
            self.drive
            and self.sent
            and self.rotated
            and not self.exit_conflict
            and self.j.current["kind"] == "go"
            and not self.trail.active
            and lock.last_ray
            and lock.identity
            and not self.j.confirmed
            and self.executive.retries["停车观察"] < 2
        ):
            return False
        self.executive.retries["停车观察"] += 1
        self.record("stall_observe", identity=lock.identity)
        track = self.c.feedback.track
        if self.instance_key and track.view(time.monotonic())["still"]:
            self.tracked_stamps(track.generation)
        return True

    def tracked_stamps(self, generation):
        """Run once at a stopped endpoint. Never seed a new track after loss."""
        if not self.instance_key or self.instance_key[:2] != (self.j.index, generation):
            return set()
        if self.instance_support is None:
            self.instance_support = set()
            frames, self.instance_frames = self.instance_frames, []
            if len(frames) >= 4:
                start = time.perf_counter()
                try:
                    result = instance.trace(frames, self.instance_key[2])
                    result["recovered"] = instance.recover_refs(frames, result["track"])
                except Exception as exc:
                    result = dict(end="unavailable", track=[], error=type(exc).__name__)
                self.check()
                self.record(
                    "instance_trace",
                    ms=round((time.perf_counter() - start) * 1000),
                    frames=len(frames),
                    **result,
                )
                if len(result["track"]) >= 4:
                    self.instance_support = {p["stamp"] for p in result["track"]}
                    self.instance_support.update(result.get("recovered", []))
        return self.instance_support

    def endpoint_candidate(self, obs, pose, generation, stamp, jpeg, weak):
        """At STOP only. Recover a close lateral view without crediting an old image."""
        lock = self.executive.landmark
        if not (
            self.drive
            and self.c.authorized
            and self.sent
            and (self.stops or self.rotated)
            and pose
            and lock.last_ray
            and lock.last_ray[2] == generation
            and lock.identity
            and self.trail.generation == generation
            and not self.j.confirmed
            and not self.picture_ids
            and not self.trail.active
            and (
                weak
                or obs["action"] in ("help", "ambiguous")
                or (obs.get("semantic") and not obs["target_visible"])
            )
            and lock.last_ray[0].distance(pose) >= 0.6
        ):
            return
        key = (self.j.index, round(pose.x * 3), round(pose.y * 3), round(pose.yaw * 3))
        if key in self.endpoint_checks or len(self.endpoint_checks) >= 2:
            return

        def candidate(supported):
            return instance.select_reference(
                self.approach_frames, self.j.index, generation, stamp, pose, supported
            )

        track = self.c.feedback.track
        sample = candidate(set())
        if not sample or not track.view(time.monotonic())["still"]:
            return
        supported = self.tracked_stamps(generation)
        if supported:
            sample = candidate(supported)
        if track.generation != generation or not track.view(time.monotonic())["still"]:
            return
        t, img = sample
        self.endpoint_checks.add(key)
        ctx = dict(
            goal=landmark_goal(self.j.current["goal"]),
            required_appearance=lock.identity,
        )
        proof = self.ask("inspect_endpoint", ctx, [jpeg, img])
        self.check()
        self.record(
            "endpoint_check",
            stamp=stamp,
            approach_stamp=t,
            tracked=t in supported,
            **proof,
        )
        if not proof["near_same"]:
            return dict(
                obs, action="ambiguous", instruction="Stop.", evidence=proof["evidence"]
            )
        return dict(
            obs,
            action="arrived",
            match=0,
            instruction="Stop.",
            target_identity=lock.identity,
            target_visible=True,
            target_consistent=True,
            target_x=proof["target_x"],
            base_y=proof["base_y"],
            evidence=proof["evidence"],
            endpoint=True,
        )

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
                if issue:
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
        candidate = GridGuide.make(
            self.grid,
            Mark(guide.path[0].id, pose, self.here),
            guide.path[-1],
            guide.refine_goal,
        )
        original = path_length(guide.path)
        length = path_length(candidate.path) if candidate else None
        self.record(
            "grid_candidate",
            original_m=original,
            planned_m=length,
            sources=self.grid.sources,
            return_samples=len(loop),
        )
        if length and length < original:
            return candidate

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
            bearing == "observed" or self.grid.uses_new_floor(selection.path)
        ):
            return
        # An empty map supplies no constraint on where the RGB policy may look.
        # Keep the map for recovery. Never paint the unmeasured chord as free.
        return HomeGuide(Mark(guide.path[0].id, pose, self.here), home)

    def adopt_grid(self, candidate, original):
        self.trail.active = candidate
        length = path_length(candidate.path)
        self.record(
            "grid_route",
            original_m=original,
            planned_m=length,
            sources=self.grid.sources,
            points=[[m.pose.x, m.pose.y] for m in candidate.path],
        )
        self.mark(f"通行栅格 A* · {original:.1f} → {length:.1f} 米")
        return candidate

    @staticmethod
    def vicinity_goal(goal):
        return bool(
            re.search(
                r"(?:附近|旁边|近旁|跟前)处?(?:[，, ]*并?停(?:下|车|稳))?[。！! ]*$"
                r"|^(?:go|walk|move|stop|approach)\s+near(?:by)?\b",
                goal,
                re.I,
            )
            and not re.search(
                r"穿过|经过|绕过|[0-9一二三四五六七八九十两半]\s*(?:厘?米|m\b|meters?\b)",
                goal,
                re.I,
            )
        )

    def scale_review(self, goal, pose, *, projection=None):
        """Continuous optical approach with an explicit, non-metric stop goal."""
        tracker = (
            self.box_flow if self.park_box else self.growth if self.park_scale else None
        )
        return bool(
            tracker
            and self.growth_origin
            and not self.approach_watch
            and not self.park_watch
            and not self.picture_ids
            and (self.park_box or "跟前" not in goal)
            and self.vicinity_goal(goal)
            and (
                projection is not None
                or tracker.nearby(self.growth_origin.distance(pose))
            )
        )

    def range_source(self, goal, pose, stamp, jpeg):
        """Choose who measures proximity before seeing any language-model answer."""
        if self.picture_ids or not self.vicinity_goal(goal):
            return "semantic", None
        if (
            self.park_watch
            and self.growth
            and self.park_watch.distance(pose) <= 1.55
            and self.park_watch.origin.distance(pose) >= 1
            and self.growth.stop_component(jpeg)
        ):
            return "map_growth", None
        if self.park_box and self.box_flow:
            # Only bridge braking latency on the first view. A second view is
            # already gated by the same-pose, same-session stationary check.
            first = self.local_range_stamp if self.j.confirmed else stamp
            if (
                not self.box_flow.stamp
                or not first
                or not 0 <= first - self.box_flow.stamp <= 3
            ):
                return "semantic", None
        if self.scale_review(goal, pose):
            return "optical", None
        if (
            self.park_box
            and self.box_flow
            and self.growth_origin
            and not self.park_watch
            and self.observation_rgb
            and self.observation_rgb[0] == stamp
        ):
            projection = self.box_flow.stop_projection(
                self.observation_rgb[1], self.growth_origin.distance(pose)
            )
            if projection and self.scale_review(goal, pose, projection=projection):
                self.record("stop_projection", stamp=stamp, **vars(projection))
                return "projected", projection
        return "semantic", None

    def observe(self, dest, recheck=None):
        c = self.c
        self.register_route()
        stamp, jpeg = self.frame()
        with c.lock:
            self.check()
            leg = self.continuation
            if leg and leg.stationary is None and stamp > leg.frames[-1][0]:
                leg.stationary = (stamp, jpeg)
            graph = c.db.view(self.site)
            names = {n["id"]: n["name"] for n in graph["nodes"]}
            pose = paired_pose(c.feedback.track, stamp)
            generation = c.feedback.track.generation
            # Normal navigation already has a fixed semantic target. Don't
            # compare it to every previous viewpoint in the building.
            needs_location = bool(
                self.picture_ids
                or dest
                or self.j.current["kind"] == "revisit"
                or self.search_phase == "B"
            )
            anchor = None
            photos = []
            if needs_location:
                nearby = [
                    k
                    for k in (
                        self.here,
                        dest,
                        *self.observed_path[:2],
                        *self.picture_ids,
                    )
                    if k in names
                ]
                candidates = nearby + c.db.spatial.candidates(self.site)
                anchor = c.db.spatial.locate(self.site, jpeg, candidates)
                if anchor:
                    self.record("map_anchor", node=anchor, stamp=stamp)
                    if (
                        anchor == dest
                        and self.trail.active
                        and self.trail.active.path[-1].node == dest
                        and pose
                        and pose.distance(self.trail.active.path[-1].pose) <= 0.6
                    ):
                        photos = [
                            (k, c.db.photo(self.site, k))
                            for k in dict.fromkeys(candidates)
                            if k in names
                        ][:6]
                elif not self.here or recheck or not nearby:
                    photos = c.db.gallery(self.site)
                else:
                    photos = [
                        (k, c.db.photo(self.site, k)) for k in dict.fromkeys(nearby)
                    ]
        started = time.monotonic()
        query = None
        try:
            ranked, best_views = c.vision.match(jpeg, photos, query)
        except Exception:
            ranked, best_views = [], {}
            self.mark("本地检索不可用，沿用路线和视觉核验")
        elapsed = round((time.monotonic() - started) * 1000)
        with c.lock:
            self.check()
            ranked = self.executive.candidates(ranked, pose)
            self.executive.visit(pose)
            if (
                pose
                and self.executive.mode == "Explore"
                and not self.executive.branches.returning
            ):
                self.executive.branches.advance(pose)
            c.retrieval = (
                dict(node=ranked[0][0], score=ranked[0][1], ms=elapsed)
                if ranked
                else None
            )
            if self.search_phase == "B" and self.here == dest:
                # A remembered observer location is not proof that we are still there.
                self.here = None
            if self.j.current["kind"] == "revisit" and not dest:
                goal = self.j.current["goal"]
                candidates = [
                    k
                    for k, n in names.items()
                    if n == goal or (len(goal) >= 2 and goal in n)
                ]
                if len({node for label, node in self.j.visits if label == goal}) > 1:
                    raise RuntimeError("本次已有多个同名目标，未改绑历史实例")
                memory = c.db.store.lookup(self.site, goal)
                if (
                    memory
                    and not memory["review_flag"]
                    and memory["approach"] in names
                    and (not candidates or set(candidates) <= set(memory["nodes"]))
                ):
                    candidates = [memory["approach"]]
                if len(candidates) != 1:
                    raise RuntimeError("没有唯一可用的重访记录，请指定场地和地点")
                dest = self.j.saved[goal] = candidates[0]
            selecting = self.trail.guide_index != self.j.index
            guide = self.trail.select(self.j)
            candidate = (
                self.grid_candidate(guide, pose, generation, dest)
                if selecting
                else None
            )
            if selecting and guide and self.j.current["kind"] == "revisit":
                history = None
                if (
                    pose
                    and pose.distance(guide.path[0].pose) <= 0.3
                    and self.trail.generation == generation
                ):
                    history = c.db.spatial.registered_return(
                        self.site, self.trail.id, guide.path, self.route_text()
                    )
                if candidate and (
                    not history or path_length(candidate.path) < path_length(history)
                ):
                    guide = self.adopt_grid(candidate, path_length(guide.path))
                elif history:
                    self.record(
                        "registered_revisit",
                        original_m=path_length(guide.path),
                        planned_m=path_length(history),
                        frames=[m.id for m in history],
                    )
                    self.trail.active = guide = Guide(history, forward=True)
                    guide.refine_goal = False
                elif (
                    guide.forward
                    and pose
                    and self.trail.generation == generation
                    and pose.distance(guide.path[0].pose) <= 0.65
                    and not c.db.spatial.closed(
                        self.site, [guide.path[0].node, *guide.nodes()]
                    )
                ):
                    short = smooth_corridor(
                        simplify_return(guide.path, self.route_text()),
                        self.route_text(),
                    )
                    if len(short) < len(guide.path):
                        self.record(
                            "revisit_smooth",
                            original_m=path_length(guide.path),
                            planned_m=path_length(short),
                            frames=[m.id for m in short],
                        )
                        self.trail.active = guide = Guide(short, forward=True)
                        guide.refine_goal = False
            alternative = None
            if self.j.current["kind"] == "return" and self.here and dest:
                distance = path_length(guide.path) if guide else math.inf
                if not guide or (
                    not self.sent
                    and pose
                    and not isinstance(guide, HomeGuide)
                    and guide.path[0].node in (None, self.here)
                    and pose.distance(guide.path[0].pose) <= 0.65
                ):
                    closed = guide and c.db.spatial.closed(
                        self.site, [self.here, *guide.nodes()]
                    )
                    if (
                        selecting
                        and guide
                        and not closed
                        and self.trail.generation == generation
                    ):
                        short = smooth_corridor(
                            simplify_return(guide.path, self.route_text()),
                            self.route_text(),
                        )
                        history = c.db.spatial.registered_return(
                            self.site, self.trail.id, short, self.route_text()
                        )
                        home = self.home_candidate(guide, pose, candidate, history)
                        if home:
                            outbound_m = distance
                            self.trail.active = guide = home
                            distance = path_length(home.path)
                            self.record(
                                "home_goal",
                                node=dest,
                                frame=home.path[-1].id,
                                origin=vars(pose),
                                goal=vars(home.path[-1].pose),
                                outbound_m=outbound_m,
                                range_m=path_length(home.path),
                            )
                        elif candidate and path_length(candidate.path) < path_length(
                            history or short
                        ):
                            guide = self.adopt_grid(candidate, distance)
                            distance = path_length(guide.path)
                        elif history or len(short) < len(guide.path):
                            old = distance
                            plan = history or short
                            self.trail.active = guide = Guide(
                                plan, forward=bool(history)
                            )
                            distance = path_length(plan)
                            self.record(
                                "registered_return"
                                if history
                                else "return_loop_removed",
                                original_m=old,
                                planned_m=distance,
                                frames=[m.id for m in plan],
                            )
                            kind = "已配准历史通路" if history else "实走走廊简化"
                            self.mark(f"返程{kind} · {old:.1f} → {distance:.1f} 米")
                    alternative = c.db.spatial.return_path(
                        self.site,
                        self.here,
                        dest,
                        self.route_text(),
                        math.inf if closed else distance,
                    )
                    if closed and not alternative:
                        raise RuntimeError(
                            "原返程通路已标记受阻，暂无符合要求的实走替代路线"
                        )
                if alternative:
                    self.grid = None
                    self.trail.active = guide = None
                    if self.observed_path != alternative:
                        self.record("map_return", start=self.here, path=alternative)
                        self.mark(
                            "地图选路 · 实走通路 " + " → ".join(map(str, alternative))
                        )
            c.hint = self.hint = None
            if guide:
                track = c.feedback.track
                self.trail.bind(track.generation)
                if not pose:
                    raise RuntimeError("返程画面与里程无法配对")
                self.hint_pose = pose
                self.observation_pose = (stamp, pose, generation)
                candidate = guide.reconnect(pose)
                self.hint = guide.hint(pose)
                if candidate and candidate > guide.cursor:
                    ctx_rejoin = (guide, candidate, pose, generation)
                else:
                    ctx_rejoin = None
                self.hint["can_align"] = (
                    abs(self.hint["turn_deg"])
                    >= (18 if recheck == NEW_VIEW and self.route_attempts else 35)
                    and guide.turns < 2
                )
                c.hint = self.hint.copy()
                path = guide.nodes()
            else:
                path = alternative or (
                    c.db.path(self.site, self.here, dest) if self.here and dest else []
                )
            self.disconnected_route = bool(
                dest and self.here and self.here != dest and not path
            )
            if self.disconnected_route:
                recheck = (
                    "当前地点没有已知可用连接，仅重新定位有其他可用路线的已知地点。"
                )
            self.observed_path = path
            lock = self.executive.landmark
            focused = (
                self.j.current["kind"] == "go"
                and (lock.photo is not None or len(self.j.steps) > 1)
                and not dest
                and not guide
            )
            # Keep the explicit references and the best local matches. Recently
            # saved views of unrelated places are not part of the active goal.
            count = (
                (1 if lock.photo else 2)
                if focused
                else (3 if recheck or not self.here else 1)
            )
            recent_count = (
                5 if recheck or (dest and not self.here) else 1 if self.here else 2
            )
            choices = []
            for key in [
                *path[:2],
                dest,
                anchor,
                self.here,
                *self.picture_ids,
                *(k for k, score in ranked[:count]),
                *list(reversed(names))[
                    : 0 if focused or not needs_location or anchor else recent_count
                ],
            ]:
                if key in names and key not in choices and len(choices) < 5:
                    choices.append(key)
            refs = [dict(id=k, scene=names[k]) for k in choices]
            images = [jpeg] + [
                best_views.get(k) or c.db.photo(self.site, k) for k in choices
            ]
            if guide and self.hint["frame"] > 0:
                images.append(c.db.keyframe(self.site, self.hint["frame"]))
                refs.append(dict(route_frame=self.hint["frame"]))
            elif not guide and self.here and path:
                sequence = c.db.edge_sequence(self.site, self.here, path[0])
                if sequence:
                    # Use the measured direction only. Never invert a forward RGB view.
                    for i in sorted({1, len(sequence) // 2}):
                        approach = c.db.keyframe(self.site, sequence[i])
                        if approach:
                            images.append(approach)
                            refs.append(dict(passage=[self.here, path[0]], offset=i))
            ref_id = dest or next(
                (k for k in self.picture_ids if f"{k}" in self.j.current["goal"]), None
            )
            self.review_ref = c.db.photo(self.site, ref_id) if ref_id in names else None
            if self.person and self.search_phase != "B":
                images.append(self.person["image"])
                refs.append(dict(person=self.person["goal"]))
            step = (
                self.j.current
                if self.search_phase != "B"
                else dict(kind="return", goal="返回最后目击点")
            )
            if self.executive.branches.returning:
                step = dict(
                    kind="return", goal=f"回到之前的岔路口地点 {dest}，在路口停下"
                )
            survey = None
            original_goal = step["goal"]
            if step["kind"] == "go":
                step = dict(step, goal=landmark_goal(original_goal))
                step.pop("native_instruction", None)
                step.pop("dispatched", None)
            ctx = dict(
                current=step,
                session=dict(
                    step=self.j.index,
                    home=self.j.start,
                    last_verified=self.j.previous_place,
                    visited=self.j.visits[-6:],
                    bound_destination=dest,
                    capabilities=[
                        "inspect",
                        "navigate",
                        "map_route",
                        "turn",
                        "search",
                        "follow",
                    ],
                ),
                goal_observation=step["kind"] in ("go", "return", "revisit"),
                execution=self.executive.context(),
                localization=ranked[:3],
                short_forward_and_stop=self.short_forward(),
                destination=dest,
                waypoints=path[:2],
                references=refs,
                recent=list(self.memory),
                stops=self.stops,
            )
            if original_goal != step["goal"]:
                ctx["departure_context"] = original_goal.strip().removesuffix(
                    step["goal"]
                )
            if (
                step["kind"] == "go"
                and (
                    len(self.j.steps) > 1
                    or self.j.previous_place is not None
                    or self.executive.mode == "Explore"
                    or self.executive.seen_goal
                    or self.parked_goal()
                )
                and not guide
            ):
                ctx["visual_leg"] = True
                ctx["lock_landmark"] = True
                if (
                    self.drive
                    and not self.j.confirmed
                    and not self.picture_ids
                    and instance.available()
                ):
                    ctx["track_instance"] = True
                if pose and self.executive.departure is None:
                    self.executive.departure = (pose, generation)
                if self.j.previous_place is not None:
                    angle = self.executive.exit_bearing(pose, generation)
                    if angle is not None:
                        ctx["exit_landmark"] = dict(
                            identity=self.executive.exit_landmark.identity,
                            bearing_deg=round(math.degrees(angle)),
                        )
                    ctx["previous_place"] = self.j.previous_place
                    ctx["left_previous"] = self.executive.left_previous(
                        pose, generation
                    )
                ctx["upcoming"] = [
                    dict(step=i, goal=landmark_goal(s["goal"]))
                    for i, s in enumerate(self.j.steps)
                    if i > self.j.index and s["kind"] == "go"
                ]
                if (
                    ctx["upcoming"]
                    and self.survey_samples
                    and self.trail.generation == generation
                    and pose
                ):
                    # Read just one already archived mid-leg view at rest, once.
                    samples = [
                        (m, t)
                        for index, m, t in self.survey_samples
                        if index == self.j.index and m.pose.distance(pose) > 0.75
                    ]
                    if samples:
                        m, t = samples[len(samples) // 2]
                        past = c.db.keyframe(self.site, m.id)
                        if past:
                            survey = (m, t, past)
                            refs.append(dict(sample_frame=m.id))
                            images.append(past)
                            ctx["sample_frame"] = m.id
                spatial = self.map_hint(pose, generation)
                if spatial:
                    self.record("spatial_hint", stamp=stamp, **spatial)
                    if "bearing_deg" in spatial:
                        ctx["map_hint"] = dict(
                            bearing_deg=spatial["bearing_deg"],
                            observations=spatial["observations"],
                        )
                cue = (
                    None
                    if lock.photo or (spatial and "xy" in spatial)
                    else self.executive.recall(pose, generation)
                )
                if cue:
                    ctx["prior_sighting"], photo = cue
                    refs.append(dict(sighting=self.j.index))
                    images.append(photo)
                    self.mark(f"调用第 {self.j.index + 1} 段地标先前目击画面")
                if lock.photo:
                    if lock.last_ray and pose:
                        old, ray, epoch = lock.last_ray
                        delta = math.degrees(math.remainder(ray - pose.yaw, math.tau))
                        if (
                            epoch == generation
                            and old.distance(pose) <= 0.65
                            and abs(delta) <= 50
                        ):
                            ctx["detail_x"] = round(500 - 10 * delta)
                    ctx["locked_identity"] = lock.identity
                    refs.append(dict(locked_step=self.j.index))
                    images.append(lock.photo)
            if (
                not guide
                and path
                and step["kind"] == "revisit"
                and self.search_phase != "B"
            ):
                ctx["visual_leg"] = ctx["graph_leg"] = True
            if recheck:
                ctx["relocalize"] = recheck
            if self.hint:
                ctx["route"] = self.hint
            elif path:
                ctx["unverified_reverse"] = any(
                    [a, b] not in graph["links"]
                    for a, b in zip([self.here] + path, path)
                )
            if self.j.index and self.j.steps[self.j.index - 1]["kind"] == "turn":
                ctx["completed_turn"] = self.j.steps[self.j.index - 1]["goal"]
            use_fusion = (
                guide and self.drive and c.authorized and dest and len(guide.path) > 1
            )
            # Before the terminal area local_goal can only select the measured
            # heading or waypoint. No cloud scene match can advance this step.
            local_route = (
                use_fusion
                and not ctx_rejoin
                and (
                    not recheck
                    or (guide and recheck == NEW_VIEW and self.route_attempts > 0)
                )
                and not self.stops
                and not self.j.confirmed
                and self.here in names
                and self.here != dest
                and self.j.current["kind"] in ("return", "revisit")
                and not self.executive.branches.returning
                and not self.search_phase
                and guide.path[-1].node == dest
                and not self.hint["near"]
                and not (
                    self.j.current["kind"] == "revisit"
                    and self.j.descriptions.get(dest)
                    and self.hint["frames_left"] == 0
                    and self.hint["goal_distance_m"] <= 2.6
                    and not self.hint["can_align"]
                )
                and (isinstance(guide, HomeGuide) or self.hint["goal_distance_m"] > 1.6)
                and (self.hint["can_align"] or abs(self.hint["turn_deg"]) < 35)
                and guide.on_current_edge(pose)
                and not c.db.spatial.closed(self.site, [self.here, *path])
            )
            terminal = boundary.route_endpoint(ctx, anchor, ranked)
            if (
                terminal
                and use_fusion
                and not ctx_rejoin
                and not self.search_phase
                and guide.path[-1].node == dest
                and not self.executive.branches.returning
                and c.vision.session is not None
                and c.feedback.track.view(time.monotonic())["still"]
            ):
                self.record("local_endpoint", stamp=stamp, node=dest)
                c.cloud["local_checks"] += 1
                self.mark(terminal["evidence"])
                return terminal, stamp, jpeg
            if local_route:
                action = "align" if self.hint["can_align"] else "navigate"
                self.record(
                    "route_dispatch",
                    action=action,
                    guide=self.hint.copy(),
                    stamp=stamp,
                    grid=isinstance(guide, GridGuide),
                )
                origin = (
                    "LightNav 自主返程"
                    if isinstance(guide, HomeGuide)
                    else "通行栅格 A*"
                    if isinstance(guide, GridGuide)
                    else "本机沿实走路线定位"
                )
                note = f"{origin} · 距终点约 {self.hint['goal_distance_m']:.2f} m"
                self.mark(note)
                return (
                    dict(
                        action=action,
                        match=0,
                        scene=c.scene,
                        evidence=note,
                        instruction=route_instruction(self.hint),
                    ),
                    stamp,
                    jpeg,
                )
            home_maps = []
            if (
                use_fusion
                and not ctx_rejoin
                and not self.search_phase
                and not self.executive.branches.returning
                and step["kind"] == "return"
                and not recheck
                and self.hint["near"]
                and self.hint["goal_distance_m"] <= 0.50
                and dest == self.j.start
                and anchor in (None, dest)
                and self.trail.points
                and self.trail.points[0].node == dest
                and guide.path[-1].id == self.trail.points[0].id
                and self.sfm_cache
                and c.feedback.track.view(time.monotonic())["still"]
            ):
                home_maps = c.db.spatial.models(self.site, self.trail.id)
                original_home = self.trail.points[0]
            if isinstance(guide, (GridGuide, HomeGuide)):
                # Virtual segments are not a recorded image sequence for LoTIS.
                use_fusion = False
            if use_fusion:
                route_images = [
                    (mark.id, c.db.keyframe(self.site, mark.id))
                    for mark in window(guide)
                ]
                place_candidates = ranked if c.vision.session is not None else []
        if guide and ctx_rejoin:
            self.reconnect_route(*ctx_rejoin, stamp, jpeg)
            return
        if home_maps:
            from relocalize import verify_home

            try:
                votes = verify_home(
                    original_home, pose, home_maps, self.sfm_cache, jpeg
                )
            except Exception as exc:
                self.record("home_pnp_unavailable", error=type(exc).__name__)
                votes = 0
            if votes >= 2:
                if different(jpeg, self.frame()[1]):
                    return
                with c.lock:
                    self.check()
                    self.trail.bind(c.feedback.track.generation)
                    if (
                        not c.authorized
                        or not c.feedback.track.view(time.monotonic())["still"]
                    ):
                        return
                    note = f"起点相对位姿与 {votes} 份三维地图一致"
                    c.cloud["local_checks"] += 1
                    self.record("home_pnp", stamp=stamp, node=dest, maps=votes)
                    self.mark(note)
                    return (
                        dict(
                            action="arrived",
                            match=dest,
                            scene=names[dest],
                            evidence=note,
                            instruction="Stop.",
                            local=True,
                        ),
                        stamp,
                        jpeg,
                    )
        if use_fusion:
            self.mark("停车核对返程路标 · LoTIS")
            result = self.route_vision.observe(
                guide, pose, self.hint, place_candidates, route_images, jpeg
            )
            with c.lock:
                self.check()
                self.trail.bind(c.feedback.track.generation)
                self.hint["fusion"] = result
                c.hint = self.hint.copy()
                self.record("fusion", result=result, stamp=stamp)
                self.mark("LoTIS · " + result["status"])
            if different(jpeg, self.frame()[1]):
                self.mark("停车画面变化，重新核对路标")
                return
        archive = step["kind"] not in ("follow", "recall") and self.search_phase != "B"
        if archive:
            pic = self.sample_image(stamp, jpeg, "vlnce", review=("observe", ctx))
            self.observation_rgb = (stamp, pic) if pic else None
        pending, self.endpoint_pending = self.endpoint_pending, None
        parked = self.parked_goal()
        scale_confirmed = False
        corroborated = False
        if parked and not (
            self.drive
            and c.authorized
            and pose
            and self.park_check[1] == generation
            and c.feedback.track.view(time.monotonic())["still"]
            and lock.identity
            and not guide
            and step["kind"] == "go"
            and not dest
        ):
            raise RuntimeError("近处核验缺少稳定的原目标或静止反馈，保持停车")
        if (parked and not self.j.confirmed) or (
            pending
            and self.j.confirmed
            and pending.step == self.j.index
            and self.j.confirmed[1] == pending.first_stamp
            and pose
            and generation == pending.generation
            and pose.distance(pending.pose) <= 0.1
            and abs(math.remainder(pose.yaw - pending.pose.yaw, math.tau)) < 0.09
            and stamp > pending.after
            and not different(jpeg, self.reference)
            and c.authorized
            and c.feedback.track.view(time.monotonic())["still"]
        ):
            # The follow-up is current-only. No departure photo or suggested result.
            source, projection = (
                self.range_source(step["goal"], pose, stamp, jpeg)
                if parked
                else ("semantic", None)
            )
            identity_only = source != "semantic"
            self.record(
                "endpoint_policy",
                stamp=stamp,
                source=source,
                confirming=bool(self.j.confirmed),
            )
            changed = pending and self.j.confirmed and pending.range_source != source
            if changed:
                proof = dict(
                    near_same=False,
                    target_x=0,
                    base_y=0,
                    evidence="停车后接近证据发生变化",
                )
            else:
                target = dict(
                    goal=step["goal"],
                    required_appearance=lock.identity,
                    current_only=True,
                )
                if identity_only:
                    target["identity_only"] = True
                proof = self.ask("inspect_endpoint", target, [jpeg])
            if identity_only and not changed:

                def aligned(image):
                    x, y = proof["target_x"], proof["base_y"]
                    if source == "map_growth":
                        return self.growth.supports_stop(jpeg, x, y)
                    if projection:
                        return projection.agrees(x, y)
                    if self.park_box:
                        return self.box_flow.supports_stop(image, x, y)
                    return self.growth.supports_stop(image, x, y, strict=True)

                aligned_identity = bool(
                    proof["same_visible"]
                    and self.observation_rgb
                    and self.observation_rgb[0] == stamp
                    and aligned(self.observation_rgb[1])
                )
                scale_confirmed = aligned_identity and source != "map_growth"
                corroborated = aligned_identity and source == "map_growth"
                proof = dict(proof, near_same=aligned_identity)
                if not aligned_identity:
                    proof["evidence"] = (
                        "当前实例或位置与连续接近记录不一致 · " + proof["evidence"]
                    )
            if pending and self.j.confirmed and pending.location and proof["near_same"]:
                first_x, first_y = pending.location
                if (
                    abs(proof["target_x"] - first_x) > 120
                    or abs(proof["base_y"] - first_y) > 160
                    or proof["base_y"] < 620
                ):
                    proof = dict(
                        proof, near_same=False, evidence="两帧近景目标位置不一致"
                    )
            obs = dict(
                scene=c.scene,
                scale_confirmed=scale_confirmed or corroborated,
                endpoint=True,
                action="arrived" if proof["near_same"] else "ambiguous",
                target_visible=proof["near_same"],
                target_consistent=proof["near_same"],
                target_identity=lock.identity,
                target_x=proof["target_x"],
                base_y=proof["base_y"],
                instruction="Stop.",
                evidence=proof["evidence"],
                match=0,
                aim_x=500,
            )
            self.record("endpoint_check", stamp=stamp, approach_stamp=None, **proof)
        else:
            if parked:
                raise RuntimeError("近处核验缺少同一停车点的新画面，保持停车")
            detections = {}
            fusion = (self.hint or {}).get("fusion") or {}
            located = bool(
                use_fusion
                and step["kind"] == "revisit"
                and not self.j.confirmed
                and not recheck
                and not self.stops
                and not self.search_phase
                and not self.executive.branches.returning
                and self.hint["frames_left"] == 0
                and not self.hint["near"]
                and not self.hint["can_align"]
                and self.hint["next_place"] == dest
                and 0.8 <= self.hint["goal_distance_m"] <= 2.6
                and anchor in (None, dest)
                and guide.on_current_edge(pose)
                and fusion.get("status") == "方向一致"
                and fusion.get("place") == dest
                and fusion.get("frame") == guide.path[-1].id
                and fusion.get("visibility", 0) >= 0.90
                and fusion.get("similarity", 0) >= 0.60
            )
            if c.use_world and (
                located or (step["kind"] == "go" and not guide and not dest)
            ):
                start_world = time.monotonic()
                try:
                    detections = vocabulary.observe(jpeg, ctx)
                except Exception as exc:
                    c.use_world = False
                    self.record("world_unavailable", error=type(exc).__name__)
                self.record(
                    "world_observation",
                    stamp=stamp,
                    hits=detections,
                    ms=round(1000 * (time.monotonic() - start_world)),
                )
                self.check()
            local = (
                boundary.bound_revisit(
                    ctx, detections.get(-1), self.j.descriptions.get(dest), located
                )
                if located
                else None
            )
            if local:
                if different(jpeg, self.frame()[1]):
                    return
                with c.lock:
                    self.check()
                    self.trail.bind(c.feedback.track.generation)
                    if (
                        not c.authorized
                        or not c.feedback.track.view(time.monotonic())["still"]
                    ):
                        return
                    c.cloud["local_checks"] += 1
                    self.record(
                        "local_revisit", stamp=stamp, node=dest, frame=fusion["frame"]
                    )
            if (
                step["kind"] == "go"
                and detections.get(-1)
                and not self.picture_ids
                and ctx.get("visual_leg")
                and pose
            ):
                with c.lock:
                    self.check()
                    known = c.db.store.hint(
                        self.site, self.trail.id, step["goal"], pose
                    )
                    if (
                        known
                        and known["inliers"] >= 2
                        and "bearing_deg" in known
                        and generation == c.feedback.track.generation
                        and abs(
                            known["bearing_deg"]
                            - ctx.get("map_hint", {}).get("bearing_deg", 999)
                        )
                        < 10
                    ):
                        local = boundary.known_observation(
                            ctx, detections[-1], known["object_id"]
                        )
                        if local:
                            c.cloud["local_checks"] += 1
                            self.record(
                                "known_instance",
                                stamp=stamp,
                                instance=known["object_id"],
                            )
            if (
                not local
                and not self.sent
                and not self.stops
                and not self.j.confirmed
                and not self.j.start
                and not recheck
                and not self.picture_ids
                and not self.search_phase
                and self.executive.mode == "Navigate"
                and not self.executive.landmark.photo
            ):
                local = boundary.visible_start(ctx, detections.get(-1))
                if local:
                    if different(jpeg, self.frame()[1]):
                        return
                    ctx["visual_leg"] = ctx["lock_landmark"] = True
                    with c.lock:
                        self.check()
                        c.cloud["local_checks"] += 1
                        self.record(
                            "local_visible", stamp=stamp, label=detections[-1]["label"]
                        )
            if self.visual_hint and pose and not self.j.confirmed and not dest:
                i, epoch, ts, origin, hint = self.visual_hint
                if (
                    i == self.j.index
                    and epoch == generation
                    and 0 <= stamp - ts < 2
                    and pose.distance(origin) < 0.35
                    and abs(math.remainder(pose.yaw - origin.yaw, math.tau)) < 0.25
                ):
                    ctx["模型连续指向（仅供定位，不能证明目标身份或到达）"] = dict(
                        left_deg=round(
                            math.degrees(
                                math.remainder(hint["yaw"] - pose.yaw, math.tau)
                            )
                        ),
                        dy=hint["dy"],
                    )
            obs = local or self.ask("observe", ctx, images)
            obs = vocabulary.bind_box(obs, detections.get(-1))
            if detections and ctx.get("upcoming"):
                sights = list(obs.get("sightings", []))
                for i, hit in detections.items():
                    if i >= 0 and not any(row["step"] == i for row in sights):
                        sights.append(dict(step=i, image_x=hit["x"]))
                obs = dict(obs, sightings=sights)
        support = None
        mismatch = None
        if step["kind"] == "go" and not dest and not guide and not obs.get("endpoint"):
            mismatch = reference_conflict(step["goal"], obs)
            if mismatch:
                self.record(
                    "reference_rejected",
                    stamp=stamp,
                    reason=mismatch,
                    candidate=obs.get("target_identity"),
                )
                obs = dict(
                    obs,
                    action="ambiguous",
                    target_visible=False,
                    target_consistent=False,
                    match=0,
                    instruction="Stop.",
                    evidence=mismatch,
                    proximity="uncertain",
                    target_x=500,
                    aim_x=500,
                    base_y=0,
                    target_box=[],
                )
        if ctx.get("lock_landmark") and not mismatch:
            lock.note_terrain(obs)
            if (
                lock.last_view
                and obs.get("target_visible")
                and obs["action"] in ("navigate", "arrived")
            ):
                try:
                    support = c.vision.landmark_support(
                        lock.last_view, jpeg, obs.get("target_x")
                    )
                except Exception as exc:
                    self.record("local_view_unavailable", error=type(exc).__name__)
                    self.mark("本机地标特征不可用，保留云端复核")
                self.check()
                if support is not None:
                    self.record(
                        "landmark_support", score=round(support, 3), stamp=stamp
                    )
            # A distant departure crop is unreliable after a large viewpoint change.
            # It still vetoes movement. Allow independent, live-only arrival verification.
            weak = (
                obs["action"] == "arrived"
                and obs.get("target_visible")
                and obs.get("target_consistent") is True
                and support is not None
                and support < 0.60
                and lock.last_ray
                and pose
                and lock.last_ray[2] == generation
                and lock.last_ray[0].distance(pose) >= 0.6
                and self.sent
                and self.drive
            )
            candidate = (
                None
                if parked
                else self.endpoint_candidate(obs, pose, generation, stamp, jpeg, weak)
            )
            if candidate:
                obs = candidate
            if not dest and not self.trail.active:
                obs = lock.search(obs)
            conflict = lock.conflict(
                obs, pose, generation, None if weak or candidate or parked else support
            )
            if conflict:
                with c.lock:
                    self.check()
                    self.record(
                        "landmark_conflict",
                        reason=conflict,
                        identity=lock.identity,
                        candidate=obs.get("target_identity"),
                        stamp=stamp,
                    )
                obs = dict(
                    obs, action="ambiguous", instruction="Stop.", evidence=conflict
                )
        if (
            step["kind"] == "go"
            and obs["action"] == "arrived"
            and ctx.get("visual_leg")
        ):
            reason = None
            # When map and visual range agree, use two fresh, same-instance
            # checks. Never ask a single still image to override measured progress.
            if ctx.get("left_previous") is False:
                reason = "尚未离开上一站"
            elif self.j.previous_place and obs["match"] == self.j.previous_place:
                reason = "匹配到上一站，不能用上一站证明抵达新目标"
            elif not obs.get("target_visible"):
                reason = "本段目标未在当前画面中确认可见"
            elif (
                parked
                and self.j.confirmed
                and self.local_range_stamp == self.j.confirmed[1]
                and not (corroborated or scale_confirmed)
            ):
                reason = "第二帧未能同时确认同一近景及观察位置"
            elif (corroborated or scale_confirmed) and (
                not self.j.confirmed or self.j.confirmed[1] == self.local_range_stamp
            ):
                if scale_confirmed:
                    self.record(
                        "scale_proximity",
                        source="box_flow" if self.park_box else "visual_growth",
                        stamp=stamp,
                        travel_m=round(self.growth_origin.distance(pose), 2),
                        heights=[
                            self.box_flow.initial_height,
                            float(self.box_flow.box[3]),
                        ]
                        if self.park_box
                        else [self.growth.seed[2], self.growth.last[2]],
                        confirming=bool(self.j.confirmed),
                    )
                else:
                    self.record(
                        "local_proximity",
                        stamp=stamp,
                        remaining_m=round(self.park_watch.distance(pose), 2),
                        confirming=bool(self.j.confirmed),
                    )
                if not self.j.confirmed:
                    self.local_range_stamp = self.near_stamp = stamp
                    self.endpoint_pending = EndpointReview(
                        self.j.index,
                        stamp,
                        generation,
                        pose,
                        stamp,
                        range_source=source,
                    )
            elif (
                not self.j.confirmed
                and not parked
                and not dest
                and not guide
                and not recheck
                and not self.picture_ids
                and self.drive
                and c.authorized
                and self.sent
                and self.stops
                and ctx.get("lock_landmark")
                and lock.identity
                and self.executive.translation_requested
                and obs.get("semantic")
                and not obs.get("local")
                and obs.get("target_consistent") is True
                and obs.get("proximity") == "near"
                and obs.get("base_y", 0) >= 700
                and 0 < obs.get("target_x", 0) < 1000
                and not weak
                and not obs.get("near_ramp")
                and obs.get("ramp_path", "none") == "none"
                and pose
                and generation == c.feedback.track.generation
                and c.feedback.track.view(time.monotonic())["still"]
            ):
                # A grounded semantic arrival after LightNav STOP is observation
                # one. Check proximity AND identity on the next independent frame.
                self.park_goal("semantic_stop")
                self.near_stamp = stamp
                self.endpoint_pending = EndpointReview(
                    self.j.index,
                    stamp,
                    generation,
                    pose,
                    stamp,
                    (obs["target_x"], obs["base_y"]),
                )
            elif not self.j.confirmed:
                # The first candidate needs a positive proximity assessment before
                # it can create a place. No old frames, goal history or model answer.
                current_stamp, current_image = self.frame()
                if current_stamp <= stamp or different(jpeg, current_image):
                    reason = "缺少新鲜稳定的到达核验画面"
                else:
                    target = dict(goal=step["goal"])
                    if lock.identity:
                        target["required_appearance"] = lock.identity
                    if archive:
                        self.sample_image(
                            current_stamp,
                            current_image,
                            "vlnce",
                            review=("inspect_arrival", target),
                        )
                    proof = self.ask("inspect_arrival", target, [current_image])
                    with c.lock:
                        self.check()
                        self.record(
                            "arrival_check",
                            goal=step["goal"],
                            stamp=current_stamp,
                            **proof,
                        )
                    if proof["proximity"] != "near":
                        edge = arrival_edge(obs, proof)
                        if edge and step["kind"] == "go" and not dest and not guide:
                            obs = dict(obs, arrival_edge=edge)
                        reason = "独立实况未确认已到近处 · " + proof["evidence"]
                        ex = self.executive
                        if (
                            self.drive
                            and c.authorized
                            and not dest
                            and not guide
                            and obs.get("semantic")
                            and obs.get("target_consistent")
                            and obs.get("target_visible")
                            and lock.identity
                            and proof["proximity"] == "distant"
                        ):
                            obs = dict(obs, distance_conflict=True)
                        if (
                            obs.get("distance_conflict")
                            and not self.short_forward()
                            and not self.stops
                            and ex.translation_requested
                            and not lock.arrival_ray
                            and not weak
                            and not obs.get("near_ramp")
                            and obs.get("ramp_path", "none") == "none"
                            and not ex.retries["近景接近"]
                            and c.feedback.track.view(time.monotonic())["still"]
                        ):
                            plan = distance_review(obs, proof)
                            if (
                                plan
                                and plan.get("degrees")
                                and not ex.retries["近景对准"]
                            ):
                                obs = dict(obs, distance_turn=plan["degrees"])
                            elif plan and plan.get("centered"):
                                # A single approach by the normal policy, never
                                # a velocity from the verifier or a completed leg.
                                obs = local_goal(
                                    dict(
                                        obs,
                                        proximity="distant",
                                        distance_approach=True,
                                        evidence=reason,
                                    ),
                                    ctx,
                                )
                                reason = None
                    else:
                        self.near_stamp = stamp
                        if obs.get("endpoint") or (
                            obs.get("semantic")
                            and lock.identity
                            and pose
                            and self.rotated
                        ):
                            self.endpoint_pending = EndpointReview(
                                self.j.index,
                                stamp,
                                generation,
                                pose,
                                current_stamp,
                            )
            elif not dest and ctx.get("lock_landmark") and obs["match"] in choices:
                with c.lock:
                    self.check()
                    obs = self.stable_arrival(obs, stamp, pose, generation, support)
            if reason:
                reason = f"{reason}。本段终点是{step['goal']}。若仍在远处，按当前可见通路重新规划。"
                with c.lock:
                    self.check()
                    self.record(
                        "arrival_rejected",
                        reason=reason,
                        match=obs["match"],
                        stamp=stamp,
                    )
                obs = dict(
                    obs, action="ambiguous", instruction="Stop.", evidence=reason
                )
        elif (
            not obs.get("semantic")
            and (
                ctx.get("prior_sighting")
                or obs.get("near_ramp")
                or obs.get("ramp_path") in ("ramp_on_left", "ramp_on_right")
                or (
                    ctx.get("lock_landmark")
                    and self.j.index in self.executive.sightings
                )
            )
            and obs["action"] == "navigate"
            and obs.get("target_visible")
            # The local visual check already rejects an unclear or blocked
            # corridor. A second answer could never make that decision valid.
            and obs.get("clear_leg", True)
            and obs.get("ramp_path") not in ("blocked", "unknown")
        ):
            current_stamp, current_image = self.frame()
            if current_stamp <= stamp or different(jpeg, current_image):
                self.mark("需新鲜且稳定的实况核验先前地标")
                return
            # Cloud rechecks see only the fresh view. Neither verification
            # path can originate an action or declare arrival.
            check_ctx = dict(current=step)
            if (
                ctx.get("lock_landmark")
                and "target_x" in obs
                and obs.get("base_y", 0) < 650
            ):
                check_ctx["detail_x"] = obs["target_x"]
            if "ramp_path" in obs:
                check_ctx["aim_x"] = obs["aim_x"]
            local_score = None
            if (
                ctx.get("lock_landmark")
                and not recheck
                and lock.can_verify_locally(obs, pose, generation, support)
            ):
                # No cached decision. Compare the locked region on a second fresh image.
                try:
                    local_score = c.vision.landmark_support(
                        lock.last_view, current_image, obs["target_x"]
                    )
                except Exception:
                    local_score = None
                self.check()
            if local_score is not None and local_score >= 0.80:
                with c.lock:
                    self.check()
                    c.cloud["local_checks"] += 1
                    self.record(
                        "local_view",
                        stamp=current_stamp,
                        support=support,
                        score=local_score,
                    )
                    self.mark("DINOv2 双帧核对已锁定地标 · 省去重复看图")
            else:
                if archive:
                    self.sample_image(
                        current_stamp,
                        current_image,
                        "vlnce",
                        review=("inspect_view", check_ctx),
                    )
                proof = self.ask("inspect_view", check_ctx, [current_image])
                if ctx.get("lock_landmark"):
                    lock.note_terrain(proof)
                    lock.independent = bool(
                        proof["visible"]
                        and proof.get("ramp_path") == "none"
                        and not lock.terrain
                    )
                if not proof["visible"]:
                    obs = dict(
                        obs,
                        action="ambiguous",
                        instruction="Stop.",
                        target_visible=False,
                        evidence="单独查看实况未确认先前地标，不能沿旧图行走",
                    )
                else:
                    confirmation = None
                    first = obs.get("ramp_path")
                    if disputed_side(obs, proof):
                        # Keep the exact same aim. Do not tell the verifier
                        # which side was suggested, or supply earlier frames.
                        fresh_stamp, fresh = self.frame()
                        if fresh_stamp <= current_stamp or different(jpeg, fresh):
                            self.mark("通路复核需要新鲜稳定画面，重新观察")
                            return
                        self.mark("核对侧面坡道与通路间距 · 保持停车")
                        confirm_ctx = dict(current=step, aim_x=obs["aim_x"])
                        if archive:
                            self.sample_image(
                                fresh_stamp,
                                fresh,
                                "vlnce",
                                review=("inspect_view", confirm_ctx),
                            )
                        confirmation = self.ask("inspect_view", confirm_ctx, [fresh])
                    obs = corridor_check(obs, proof, confirmation)
                    self.record(
                        "corridor",
                        aim_x=obs["aim_x"],
                        main=first,
                        confirmation=confirmation and confirmation.get("ramp_path"),
                        check=proof.get("ramp_path"),
                        side_verified=obs.get("side_verified", False),
                        issue=obs.get("corridor_issue"),
                    )
        # A broad scene match can still name the original start several
        # metres away. Never relabel that node as this first destination.
        if (
            ctx.get("visual_leg")
            and step["kind"] == "go"
            and not dest
            and self.j.index == 0
            and self.j.start
            and obs["action"] == "arrived"
            and obs["match"] == self.j.start
            and self.executive.departure
            and self.executive.left_previous(pose, generation)
            and self.executive.departure[0].distance(pose) > 0.8
        ):
            self.record("start_alias_rejected", node=self.j.start, stamp=stamp)
            obs = dict(obs, match=0)
        if obs["match"] and obs["match"] not in choices:
            obs = dict(obs, action="ambiguous", evidence="返回的地点编号不在参照中")
        if different(jpeg, self.frame()[1]):
            self.mark("画面变化过大，丢弃旧决策")
            return
        with c.lock:
            self.check()
            if ctx.get("visual_leg"):
                if self.drive and (
                    not pose or generation != c.feedback.track.generation
                ):
                    raise RuntimeError("地标画面与里程未配对，保持停车")
                self.hint_pose = pose
                self.observation_pose = (stamp, pose, generation)
                if (
                    step["kind"] == "go"
                    and obs["action"] == "navigate"
                    and ctx.get("left_previous") is False
                    and self.here == self.j.previous_place
                    and obs["match"]
                    and obs["match"] != self.here
                ):
                    # Rotating at a verified stop cannot relocate us to a new node.
                    self.record(
                        "stationary_match",
                        stamp=stamp,
                        node=self.here,
                        candidate=obs["match"],
                    )
                    obs = dict(obs, match=self.here)
                self.survey_samples.clear()
                if survey:
                    m, t, past = survey
                    self.store_sightings(
                        obs.get("past_sightings", []),
                        ctx,
                        m.pose,
                        generation,
                        t,
                        past,
                        m.id,
                    )
                if obs["action"] in ("navigate", "arrived") or (
                    self.sent and self.stops
                ):
                    self.store_sightings(
                        obs.get("sightings", []), ctx, pose, generation, stamp, jpeg
                    )
                if obs.get("semantic"):
                    self.record(
                        "local_dispatch",
                        action=obs["action"],
                        visible=obs["target_visible"],
                        instruction=obs["instruction"],
                    )
                    self.mark("本机规划 · " + obs["instruction"])
                elif obs["action"] == "navigate" and "aim_x" in obs:
                    self.mark(
                        f"当前通路横坐标 {obs['aim_x']}/1000 · {'目标可见' if obs['target_visible'] else '目标不可见'}"
                    )
            c.scene = obs["scene"]
            if obs.get("action") in ("navigate", "arrived", "align", "person"):
                self.memory.append([obs["scene"], obs["instruction"]])
            self.mark(obs["evidence"])
        return obs, stamp, jpeg

    def track_sighting(self, stamp, jpeg):
        # Keep a single reference in RAM, updated only on consecutive visibility.
        pose = paired_pose(self.c.feedback.track, stamp)
        if self.person and self.sent and pose:
            self.last_sighting = (stamp, jpeg, pose, self.c.feedback.track.generation)

    def commit_sighting(self):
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
        self.here = self.c.current = node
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
                c.current = self.here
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
            pred = nav.step(jpeg, self.c.local)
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
                c.local = "Move straight forward a short distance and stop."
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
                pred = nav.step(jpeg, c.local)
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
                    c.pred = dict(**pred, limited=speed)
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

    def arm_plan(self, course, pred, stamp, row, veto, issued):
        # The tick can refine an already issued command but cannot keep it
        # alive beyond the original SDK watchdog or act on a stale image.
        self.plan = dict(
            course=course,
            origin=paired_pose(self.c.feedback.track, stamp),
            pred=pred,
            stamp=stamp,
            row=row["t"],
            expiry=issued + COMMAND_TIMEOUT_S,
            veto=veto,
        )

    def control_tick(self, now):
        """Called by the console clock, under the same lock as STOP."""
        c = self.c
        rows = c.feedback.track.rows
        if (
            self.progress
            and rows
            and not self.rotated
            and self.progress.loop(Pose.from_row(rows[-1]))
        ):
            self.rotated = True
            self.brake()
            self.mark("转向后平移进展不足，停车重新定位")
        p = self.plan
        if not p:
            return
        if (
            not c.valid(self.v)
            or not c.authorized
            or not c.motor
            or now >= p["expiry"]
            or now - p["stamp"] >= MAX_FRAME_AGE_S
            or now - c.last_beat > 0.3
            or c.feedback.expected_stop is not None
        ):
            self.plan = None
            return
        if p["veto"] is not None and p["veto"].is_set():
            self.brake()
            return
        if not rows or rows[-1]["t"] <= p["row"]:
            return
        row = rows[-1]
        p["row"] = row["t"]
        speed = p["course"].command(p["pred"], row, self.watch_guide)
        if speed is None:
            self.brake()
            self.route_hit = True
            return
        if self.reject_departure(speed):
            return
        try:
            self.emit(speed, p["stamp"], deadline=p["expiry"])
        except StalePrediction:
            self.plan = None

    def reject_departure(self, speed):
        """Check departure commands and feedback corrections under the control lock."""
        if self.exit_conflict:
            return True
        ex = self.executive
        if (
            not (self.watch_visual or isinstance(self.watch_guide, ViewpointGuide))
            or not ex.exit_landmark
            or not any(speed[:2])
        ):
            return False
        track = self.c.feedback.track
        pose = Pose.from_row(track.rows[-1]) if track.rows else None
        old = ex.exit_bearing(pose, track.generation)
        if old is None:
            return False
        if not departure_overlap(old, speed, COMMAND_TIMEOUT_S):
            return False
        self.exit_conflict = True
        self.brake()
        self.c.pred = None
        self.record(
            "departure_conflict",
            bearing_deg=round(math.degrees(old), 1),
            rejected=list(speed),
        )
        self.mark("离站动作指向近处上一站，已停车重新选路")
        return True

    def emit(self, speed, stamp, deadline=None):
        with self.c.lock:
            self.check()
            now = time.monotonic()
            if not self.drive or not self.c.authorized or now - self.c.last_beat > 0.3:
                raise RuntimeError("监护失联")
            if now - stamp > MAX_FRAME_AGE_S:
                raise StalePrediction("画面过期，未发送动作")
            speed = checked_velocity(speed)
            if any(speed) and self.parked_goal():
                self.brake()
                raise RuntimeError("原目标近处核验中，不下发运动")
            if any(speed):
                fb = self.c.feedback
                if (
                    fb.trip is not None
                    and fb.command_since is None
                    and not fb.track.ready(now)
                ):
                    fb.guard(now)
                    raise StalePrediction("起步前反馈尚未稳定，等待新预测")
                fb.sending(now, speed)
            else:
                self.c.feedback.stopped_command()
            self.c.motor.send(
                speed, deadline if deadline is not None else self.trial_deadline
            )
            if speed[0] or speed[1]:
                self.executive.translation_requested = True
            trial = self.c.feedback.track.record
            self.record(
                "request",
                speed=list(speed),
                frame=stamp,
                controller=deadline is not None,
                trial=trial.get("id") if trial else None,
            )
            self.sent = self.sent or any(speed)

    def brake(self):
        with self.c.lock:
            self.plan = None
            if self.c.valid(self.v) and self.c.motor:
                was_moving = self.c.motor.moving
                self.c.motor.send(ZERO)
                if was_moving:
                    self.record("brake", speed=list(ZERO))
                self.c.feedback.stopped_command()

    def await_stop(self):
        # A fast cloud response must not race the independent feedback window.
        while self.drive:
            with self.c.lock:
                self.check()
                if self.c.feedback.expected_stop is None:
                    return
            time.sleep(0.04)

    def discard_late(self, age, pred, tracker):
        # Keep the operator's current run, never extend or replay the previous velocity.
        self.brake()
        tracker.good = 0
        with self.c.lock:
            self.check()
            self.c.pred = None
            self.c.skipped += 1
            self.mark(
                f"已跳过迟到预测 · 帧龄 {round(age * 1000)} ms · 推理 {pred.get('ms', '—')} ms · 自动取新帧"
            )
        self.await_stop()
        self.check()

    def start_review(self, task, instruction, jpeg):
        """A segment-local veto. The background worker has no motor or route API."""
        veto = threading.Event()
        ref = (
            self.person["image"]
            if task == "tracking" and self.person
            else self.review_ref
        )
        images = [jpeg, ref] if ref else [jpeg]
        ctx = dict(current=self.j.current.copy(), instruction=instruction)

        def review():
            try:
                answer = self.ask_once("review", ctx, images)
                if answer["action"] != "continue":
                    veto.set()
            except Exception:
                # Reobserve while stopped. Never retry from this thread.
                veto.set()

        self.review_thread = threading.Thread(target=review, daemon=True)
        self.review_thread.start()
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
            self.c.hint = dict(guide.hint(pose), can_align=False)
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
            and not (self.c.pred or {}).get("stop")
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
            and not (self.c.pred or {}).get("stop")
            and (
                guide.continue_edge(pose, previous)
                or (type(guide) is Guide and guide.roll_dense(pose, previous))
            )
        ):
            next_mark = guide.path[guide.target]
            self.hint = self.c.hint = dict(guide.target_hint(pose), can_align=False)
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
        c = self.c
        pending_approach, self.pending_approach = self.pending_approach, None
        native = bool(
            task == "vlnce"
            and self.j
            and not self.j.done
            and self.j.current.get("native_instruction") == instruction
            and not self.j.current.get("dispatched")
        )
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
        with c.lock:
            self.check()
            c.local = instruction
            c.pred = None
            self.record("segment", task=task, instruction=instruction, guide=self.hint)
        self.mark("等待 LightNav · " + task)
        started = time.monotonic()
        tracker = TargetCheck()
        count = 0
        leg_key = veto = None
        last_stop = False
        self.leg_frames.clear()
        self.approach_frames.clear()
        self.instance_key, self.instance_seed = self.instance_seed, None
        self.instance_frames.clear()
        self.instance_support = None
        self.endpoint_checks.clear()
        self.endpoint_pending = None
        if task != "vlnce":
            self.close_continuation()
        previous_leg, self.continuation = self.continuation, None
        nav = previous_leg.nav if previous_leg else None
        try:
            if nav is None:
                nav = c.engines.open(task, lambda: c.valid(self.v))
            if self.drive and time.monotonic() - started > 3:
                self.mark("模型已切换，重新观察")
                return
            self.wait_authorization()
            if self.drive and (
                time.monotonic() - started > 5
                or (self.reference and different(self.reference, self.frame()[1]))
            ):
                return
            if pending_approach and task == "vlnce":
                index, generation, image, obs = pending_approach
                if (
                    not c.authorized
                    or self.j.index != index
                    or self.reference is not image
                    or c.feedback.track.generation != generation
                ):
                    return
                self.prepare_approach(obs)
            self.mark(("只读预测" if not self.drive else "现场监护中") + " · " + task)
            short_leg = task == "vlnce" and self.j is not None and self.short_forward()
            with c.lock:
                self.check()
                self.route_hit = self.grid_deviation = False
                self.rotated = self.exit_conflict = False
                intentional = native and bool(
                    re.search(r"\bturn (?:left|right)\b", instruction, re.I)
                )
                self.progress = (
                    Progress(intentional) if self.drive and task == "vlnce" else None
                )
                if native and self.drive and not self.j.start:
                    stamp, jpeg = self.frame()
                    if not c.authorized or paired_pose(c.feedback.track, stamp) is None:
                        raise RuntimeError("连续导航起点缺少同步里程")
                    self.j.start = self.here = c.current = c.db.save(
                        self.site, "连续导航起点", jpeg
                    )
                    self.remember(stamp, jpeg, "start", self.here)
                    self.executive.departure = (
                        paired_pose(c.feedback.track, stamp),
                        c.feedback.track.generation,
                    )
                    self.checkpoint()
                self.watch_guide = (
                    self.trail.active if self.drive and task == "vlnce" else None
                )
                self.watch_visual = (
                    self.drive
                    and task == "vlnce"
                    and self.visual_leg
                    and not self.watch_guide
                )
                track = c.feedback.track
                if (
                    self.watch_visual
                    and self.j
                    and self.j.current["kind"] == "go"
                    and self.executive.landmark.photo
                    and self.executive.mode == "Navigate"
                    and track.rows
                ):
                    # A rephrased local instruction is valid on the same
                    # server session. The locked goal, not the text, owns it.
                    leg_key = (
                        self.j.index,
                        track.generation,
                        "go",
                        self.executive.landmark.identity,
                    )
                elif self.watch_guide and self.j and track.rows:
                    leg_key = (
                        self.j.index,
                        track.generation,
                        "route",
                        self.watch_guide,
                    )
                if leg_key:
                    pose = Pose.from_row(track.rows[-1])
            seed = ()
            if previous_leg:
                if leg_key:
                    seed = previous_leg.seed(leg_key, pose, *self.frame())
                reused = bool(seed and nav.alive)
                if not reused:
                    nav.close()
                    nav = None
                    self.check()
                    nav = c.engines.open(task, lambda: c.valid(self.v))
                    if time.monotonic() - started > 3:
                        self.mark("模型已切换，重新观察")
                        return
                    for _, image in seed:
                        self.check()
                        nav.step(image, "")
                    if seed and not previous_leg.seed(leg_key, pose, *self.frame()):
                        return
                if seed:
                    self.check()
                    self.leg_frames.extend(seed)
                    self.record(
                        "leg_context",
                        stamps=[t for t, _ in seed],
                        reused=reused,
                        seq=nav.seq,
                    )
                    self.mark(
                        f"延续 LightNav 会话 · 已接收 {nav.seq} 帧"
                        if reused
                        else f"连接重建 · 恢复 {len(seed)} 帧行进历史"
                    )
            warmup = 0 if seed else 2
            course = ContinuousCourse() if task == "vlnce" else None
            deferred = 0
            sightings = Sightings()
            self.visual_hint = None
            if course:
                self.mark(
                    "按起点方位自主返程 · LightNav ×0.3"
                    if isinstance(self.watch_guide, HomeGuide)
                    else "沿记忆路线灵活接近"
                    if self.watch_guide
                    else "自由接近 · LightNav ×0.3"
                )
            continuous = self.drive and not short_leg and self.j is not None
            start = time.monotonic()
            # Ordinary navigation is one LightNav episode through model STOP.
            # Explicit short walks and tracking have separate session semantics.
            if task == "tracking":
                end = start + (24 if continuous else 8)
            elif continuous:
                end = self.deadline
            else:
                end = start + 3
            anchor = None
            next_check = start + 8
            prev = 0
            retry = False
            while time.monotonic() < end:
                if self.rotated or self.exit_conflict:
                    return "recheck_course"
                stamp, jpeg = self.frame()
                if stamp <= prev:
                    time.sleep(0.02)
                    continue
                # Each new prediction still uses the latest frame. While stopped,
                # don't dilute a moving history with redundant interstitial frames.
                history_start = time.perf_counter()
                history_count = 0
                if prev and not retry and not (seed and not self.sent):
                    with c.camera.lock:
                        history = [
                            (t, p) for t, p in c.camera.frames if prev < t < stamp
                        ]
                    if task == "vlnce":
                        with c.lock:
                            self.check()
                            idle = (
                                self.drive
                                and not self.sent
                                and c.feedback.command_since is None
                            )
                        history = sample_history(history, prev, stamp, stationary=idle)
                    else:
                        history = history[-4:]
                    history_count = len(history)
                    pipeline = (
                        task == "vlnce"
                        and len(history) > 1
                        and hasattr(type(nav), "history")
                    )
                    for history_stamp, image in history:
                        self.check()
                        self.sample_image(history_stamp, image, task, history=True)
                        if not pipeline:
                            nav.step(image, "")
                    if pipeline:
                        nav.history([image for _, image in history], self.check)
                    # A newer capture may have arrived during the history round trips.
                    if history:
                        with c.camera.lock:
                            if c.camera.frames and c.camera.frames[-1][0] > stamp:
                                stamp, jpeg = c.camera.frames[-1]
                history_ms = round((time.perf_counter() - history_start) * 1000)
                picked = time.monotonic()
                prev = stamp
                if self.drive and task == "vlnce" and self.j:
                    with c.lock:
                        self.check()
                        self.save_fork(stamp, jpeg)
                        self.remember(stamp, jpeg)
                        if self.check_route():
                            return
                sample = self.sample_image(stamp, jpeg, task)
                near_hit = self.check_growth(stamp, sample)
                if near_hit or (self.watch_visual and self.approach_due):
                    return
                submitted = time.monotonic()
                if isinstance(self.watch_guide, HomeGuide) and self.sent:
                    with c.lock:
                        self.check()
                        at = paired_pose(c.feedback.track, stamp)
                        update = self.watch_guide.refresh(at) if at else None
                        if update:
                            instruction = c.local = route_instruction(update)
                            self.record(
                                "home_update", stamp=stamp, instruction=instruction
                            )
                pred = nav.step(jpeg, instruction)
                last_stop = pred["stop"]
                self.check()
                now = time.monotonic()
                with c.lock:
                    self.check()
                    c.predictions += 1
                    self.plan = None
                    capture = (
                        paired_pose(c.feedback.track, stamp) if self.drive else None
                    )
                    if self.watch_visual:
                        x = pred.get("opos")
                        ray = (
                            bearing(capture, x[0])
                            if capture and x and now - stamp <= MAX_FRAME_AGE_S
                            else None
                        )
                        hint = sightings.update(pred, stamp, ray)
                        self.visual_hint = None
                        if hint:
                            self.visual_hint = (
                                self.j.index,
                                c.feedback.track.generation,
                                stamp,
                                capture,
                                hint,
                            )
                            self.record(
                                "visual_hint", stamp=stamp, pose=vars(capture), **hint
                            )
                    self.record(
                        "prediction",
                        stamp=stamp,
                        prediction=pred,
                        age_ms=round((now - stamp) * 1000),
                        history_ms=history_ms,
                        history_count=history_count,
                        picked_age_ms=round((picked - stamp) * 1000),
                        prepare_ms=round((submitted - picked) * 1000),
                        roundtrip_ms=round((now - submitted) * 1000),
                    )
                    if self.check_route(model_stop=last_stop):
                        return
                    if self.rotated or self.exit_conflict:
                        return "recheck_course"
                if self.drive and now - stamp > MAX_FRAME_AGE_S:
                    if course:
                        course.discard()
                    self.discard_late(now - stamp, pred, tracker)
                    if pred["stop"] or (veto and veto.is_set()):
                        return
                    retry = True
                    anchor = None
                    continue
                if retry:
                    self.mark("已取得新预测 · " + task)
                    retry = False
                count += 1
                speed = checked_velocity(pred["speed"])
                # The first predictions of a fresh VLN session can be transient turns.
                if (
                    self.drive
                    and task == "vlnce"
                    and count <= warmup
                    and not pred["stop"]
                ):
                    self.mark(f"静止建立画面历史 {count}/2，未下发动作")
                    with c.lock:
                        self.check()
                        c.pred = dict(**pred, limited=ZERO)
                    continue
                if self.drive and task == "vlnce" and count == warmup + 1:
                    self.mark("现场监护中 · vlnce")
                if self.watch_visual and not pred["stop"] and not pred.get("waypoints"):
                    self.brake()
                    return "recheck_course"
                if course and not pred["stop"] and pred.get("waypoints"):
                    with c.lock:
                        self.check()
                        rows = c.feedback.track.rows
                        row = rows[-1] if self.drive and rows else None
                        if (
                            self.watch_visual
                            and self.aim_pixel is not None
                            and self.trail.generation == c.feedback.track.generation
                        ):
                            capture = paired_pose(c.feedback.track, stamp)
                            if capture:
                                pred = dict(
                                    pred,
                                    target_yaw=bearing(capture, self.aim_pixel / 0.384),
                                )
                        if capture:
                            pred = dict(pred, capture_pose=capture)
                        speed = course.command(pred, row, self.watch_guide)
                        pred.pop("capture_pose", None)
                        if course.mode == "行进中对准地标":
                            self.record(
                                "moving_aim",
                                stamp=stamp,
                                pixel=self.aim_pixel,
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
                            self.record(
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
                    if speed is None:
                        self.brake()
                        self.mark("已走完本次预测轨迹，重新观察")
                        return
                if task == "tracking":
                    now = time.monotonic()
                    if pred["visible"] is None:
                        raise RuntimeError("目标可见性未知")
                    if not tracker.accept(pred["visible"], pred["stop"], now):
                        speed = ZERO
                        self.brake()
                        if tracker.recheck:
                            return
                        if tracker.search(now):
                            return "lost"
                        self.mark("跟随停车观察 · 等待连续可见")
                    else:
                        with c.lock:
                            self.check()
                            self.track_sighting(stamp, jpeg)
                            if not c.first:
                                c.first = self.person
                            self.mark("持续跟随 · " + self.person["goal"])
                with c.lock:
                    self.check()
                    c.pred = dict(**pred, limited=[round(x, 3) for x in speed])
                if pred["stop"] and task == "vlnce":
                    if self.drive and short_leg and not self.sent:
                        raise RuntimeError("LightNav 在起步前返回 STOP，未发运动指令")
                    if (
                        pred.get("apos_state") == "wait"
                        and pred.get("model_stop") is False
                        and continuous
                    ):
                        self.brake()
                        self.await_stop()
                        course.discard()
                        self.mark("LightNav 等待 · 保持会话并取新帧")
                        continue
                    self.stops += 1
                    self.mark(
                        "LightNav STOP" if short_leg else "LightNav STOP · 需视觉复核"
                    )
                    if not self.drive:
                        raise RuntimeError("预览 STOP · 尚未核实到达")
                    return
                if self.drive:
                    if now >= end:
                        break
                    if veto is not None and veto.is_set():
                        self.mark("后台观察提示复核或请求失败，停车重新观察")
                        return
                    if continuous:
                        with c.lock:
                            self.check()
                            fb = c.feedback
                            row = (
                                fb.track.rows[-1]
                                if fb.command_since is not None and fb.track.rows
                                else None
                            )
                            pending = fb.expected_stop is not None
                        if row is None:
                            anchor = None
                        elif (
                            anchor is None
                            or math.hypot(
                                row["x"] - anchor["x"], row["y"] - anchor["y"]
                            )
                            > 0.06
                            or abs(row["yaw"] - anchor["yaw"]) > 0.15
                        ):
                            anchor = row
                        elif row["t"] - anchor["t"] >= 3:
                            self.mark("底盘持续无进展，停车重新观察")
                            return "recheck_course" if task == "vlnce" else None
                        if pending:
                            if course:
                                course.discard()
                            self.await_stop()
                            continue
                        if (
                            task == "tracking"
                            and tracker.good >= 2
                            and veto is None
                            and now >= next_check
                            and now < end - 2
                            and (
                                not self.review_thread
                                or not self.review_thread.is_alive()
                            )
                        ):
                            veto = self.start_review(task, instruction, jpeg)
                    try:
                        with c.lock:
                            if self.rotated:
                                return "recheck_course"
                            if self.check_route():
                                return
                            if (
                                self.watch_visual
                                and not self.sent
                                and self.executive.exit_landmark
                                and c.feedback.track.rows
                                and not self.exit_conflict
                            ):
                                tr = c.feedback.track
                                old = self.executive.exit_bearing(
                                    Pose.from_row(tr.rows[-1]), tr.generation
                                )
                                if defer_pivot(speed, old, COMMAND_TIMEOUT_S, deferred):
                                    deferred += 1
                                    c.pred = dict(pred, limited=ZERO)
                                    self.record(
                                        "stationary_retry", attempt=deferred, raw=speed
                                    )
                                    self.mark("离站起步偏转，保持静止并延续当前会话")
                                    continue
                            if self.reject_departure(speed):
                                return "recheck_course"
                            if native and any(speed):
                                self.j.current["dispatched"] = True
                            self.emit(speed, stamp)
                            if (
                                course
                                and getattr(course, "refresh", True)
                                and pred.get("waypoints")
                                and c.feedback.track.rows
                                and any(speed)
                                and c.authorized
                                and c.motor
                            ):
                                self.arm_plan(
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
                                        t=time.monotonic(),
                                        frame=stamp,
                                        run=self.trail.id,
                                        target=self.hint,
                                        raw=pred["speed"],
                                        sent=speed,
                                        course=pred.get("course"),
                                        end=(pred.get("waypoints") or [None])[-1],
                                    )
                                )
                    except StalePrediction:
                        # Frame aged out between inference and the final dispatch check.
                        if course:
                            course.discard()
                        self.discard_late(time.monotonic() - stamp, pred, tracker)
                        retry = True
                        anchor = None
                elif count >= 5:
                    raise RuntimeError("只读预览完成 · 5 次预测，未下发动作")
            if continuous and task == "tracking":
                self.mark("连续跟随定期核验")
            elif continuous:
                raise RuntimeError("任务预算耗尽，未确认到达")
            if self.drive and short_leg and not self.sent:
                raise RuntimeError("本段未发出运动指令")
            if tracker.lost is not None:
                self.brake()
                while time.monotonic() - tracker.lost < 3:
                    self.frame()
                    time.sleep(0.05)
                return "lost"
        finally:
            with c.lock:
                boundary_only = last_stop or self.approach_due
                if (
                    leg_key
                    and (self.route_hit or (last_stop and self.stops > 0))
                    and (
                        not boundary_only
                        or (
                            self.j
                            and leg_key[2] == "go"
                            and self.j.index + 1 < len(self.j.steps)
                            and self.j.steps[self.j.index + 1]["kind"] == "go"
                        )
                    )
                    and not self.grid_deviation
                    and self.sent
                    and self.leg_frames
                    and not self.rotated
                    and not self.exit_conflict
                    and not (veto and veto.is_set())
                    and c.valid(self.v)
                    and c.feedback.track.rows
                    and c.feedback.track.generation == leg_key[1]
                ):
                    self.continuation = LegContext(
                        leg_key,
                        Pose.from_row(c.feedback.track.rows[-1]),
                        self.leg_frames,
                        nav=nav,
                    )
                    self.continuation.stop_only = boundary_only
                    nav = None  # ownership moved to the paused leg
                self.watch_guide = None
                self.watch_visual = False
                self.progress = self.plan = None
                self.brake()
                if c.valid(self.v):
                    if task == "tracking":
                        self.commit_sighting()
                    self.record(
                        "segment_end",
                        route_hit=self.route_hit,
                        model_stop=last_stop,
                        predictions=count,
                    )
                    self.flush()
            if nav is not None:
                nav.close()
