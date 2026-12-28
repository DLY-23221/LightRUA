"""Measured, local rotations. Modelled after Nav2 Spin.onRun/onCycleUpdate.

Heading recovery is read-only. The controller owns neither the task index nor
the motor and may send only angular velocity through the caller's gateway.
"""

import math
import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass

from atlas import transforms
from navigation import landmark_goal
from trail import Mark, Pose
from turns import Turn


def face_delta(pose, xy):
    dx, dy = xy[0] - pose.x, xy[1] - pose.y
    if math.hypot(dx, dy) < 0.35:
        raise RuntimeError("地标方位过近无法确定，最终朝向未完成")
    return math.degrees(math.remainder(math.atan2(dy, dx) - pose.yaw, math.tau))


@dataclass(frozen=True)
class Heading:
    site: str
    run: str
    generation: int | None
    points: Sequence[Mark]
    db: sqlite3.Connection
    hint: Callable
    home: int | None
    ref: str | None
    key: str
    node: int | None
    index: int | None

    @classmethod
    def for_step(cls, site, trail, db, journey):
        step = journey.current
        target = step.get("target", "")
        key = landmark_goal(target) if target else ""
        index = next(
            (
                i
                for i, s in enumerate(journey.steps[: journey.index])
                if s["kind"] == "go" and s["goal"] == target
            ),
            None,
        )
        return cls(
            site,
            trail.id,
            trail.generation,
            trail.points,
            db.db,
            db.spatial.hint,
            step.get("home", journey.start),
            step.get("source_run"),
            key,
            journey.saved.get(key),
            index,
        )

    def initial_delta(self, yaw, generation):
        if generation != self.generation:
            raise RuntimeError("里程参考系已变化，未确认初始朝向")
        if self.ref and self.ref != self.run:
            transform = transforms(self.db, self.site, self.run).get(self.ref)
            row = self.db.execute(
                "select yaw,node from route_frames where site=? and run=? order by id limit 1",
                (self.site, self.ref),
            ).fetchone()
            if not transform or not row or row[1] != self.home:
                raise RuntimeError("原起点朝向尚未与当前地图配准")
            target = row[0] + transform.yaw
        else:
            if not self.home or not self.points or self.points[0].node != self.home:
                raise RuntimeError("缺少出发航向记录")
            target = self.points[0].pose.yaw
        return math.degrees(math.remainder(target - yaw, math.tau))

    def _visit(self):
        for mark in reversed(self.points):
            if mark.node == self.node:
                return [mark.pose.x, mark.pose.y], "visit"
        if self.ref:
            transform = transforms(self.db, self.site, self.run).get(self.ref)
            if transform:
                row = self.db.execute(
                    "SELECT x,y FROM route_frames WHERE site=? AND run=? AND node=? AND event='place' ORDER BY id DESC LIMIT 1",
                    (self.site, self.ref, self.node),
                ).fetchone()
                if row:
                    return transform.point(*row), "registered_visit"
        raise RuntimeError("未能定位已访问的地标，最终朝向未完成")

    def facing_target(self, pose, generation, record):
        if not self.node or self.generation != generation:
            raise RuntimeError("缺少同一里程系内的目标记录，最终朝向未完成")
        xy, source = self._visit()
        if self.index is not None:
            hint = self.hint(self.site, self.run, self.index, self.key, pose)
            if (
                hint
                and hint["source"] == "local"
                and hint.get("xy")
                and math.dist(hint["xy"], xy) < 2.0
            ):
                xy, source = hint["xy"], "rays"
        delta = face_delta(pose, xy)
        record("face_plan", node=self.node, xy=xy, source=source, degrees=delta)
        return xy, delta


@dataclass(frozen=True)
class Plan:
    turn: Turn
    started: float
    initial: bool = False
    target: Sequence[float] | None = None


@dataclass(frozen=True)
class Spin:
    lock: AbstractContextManager
    check: Callable
    guard: Callable
    track: Callable
    frame: Callable
    emit: Callable
    brake: Callable
    mark: Callable
    record: Callable
    different: Callable
    initial_delta: Callable
    facing_target: Callable

    def sample(self, turn=None):
        self.check()
        now = time.monotonic()
        self.guard(now)
        track = self.track()
        if turn is not None and track.generation != turn.generation:
            raise RuntimeError("转向期间里程重置，任务未完成")
        return now, track

    def prepare(self, step, home, alignment, paused, before, reference, hint):
        now, track = self.sample()
        if not track.ready(now):
            raise RuntimeError("转向前底盘未停稳")
        row = track.rows[-1]
        yaw, generation = row["yaw"], track.generation
        if alignment is not None:
            if reference and self.different(reference, before):
                self.mark("实况已变化，重新核对转向")
                return
            if (
                hint is None
                or Pose.from_row(row).distance(hint) > 0.15
                or abs(math.remainder(yaw - hint.yaw, math.tau)) > math.radians(8)
            ):
                self.mark("姿态已变化，重新核对返程方向")
                return
            return Plan(Turn(alignment, yaw, generation), now)
        if step["kind"] == "face":
            initial = bool(step.get("initial"))
            xy = None
            if initial:
                delta = self.initial_delta(yaw, generation)
                self.record(
                    "face_plan", node=step.get("home", home), source="initial", degrees=delta
                )
            else:
                xy, delta = self.facing_target(Pose.from_row(row), generation)
            return Plan(Turn(delta if abs(delta) > 3 else 0, yaw, generation), now, initial, xy)
        turn = paused or Turn(step["degrees"], yaw, generation)
        if turn.generation != generation:
            raise RuntimeError("航向反馈已重置，无法继续转向")
        return Plan(turn, now)

    def rotate(self, plan):
        turn, last_progress = plan.turn, plan.started
        best = abs(turn.actual)
        try:
            while turn.degrees:
                stamp, _ = self.frame()
                with self.lock:
                    now, track = self.sample(turn)
                    rate = turn.update(track.rows[-1]["yaw"])
                    if not rate:
                        break
                    if abs(turn.actual) > best + 1:
                        best, last_progress = abs(turn.actual), now
                    if now - last_progress > 1.2 or now - plan.started > 10:
                        raise RuntimeError("转向无进展或超时")
                    self.emit([0, 0, rate], stamp)
                    track.record.setdefault("turn_commands", []).append([now, rate])
                time.sleep(0.05)
        finally:
            self.brake()

    def verify(self, plan):
        turn = plan.turn
        now, track = self.sample(turn)
        row = track.rows[-1]
        turn.update(row["yaw"])
        self.mark(f"转向核验 · 目标 {turn.degrees:+g}°，实测 {turn.actual:+.1f}°")
        if plan.initial or plan.target is not None:
            error = (
                self.initial_delta(row["yaw"], track.generation)
                if plan.initial
                else face_delta(Pose.from_row(row), plan.target)
            )
            if not track.ready(now) or abs(error) > 8:
                raise RuntimeError("末段朝向或停车未确认，任务未完成")
            self.record("face_verified", error_deg=error, actual=turn.actual)
        elif not track.ready(now) or abs(turn.actual - turn.degrees) > min(
            8, abs(turn.degrees) * 0.25
        ):
            raise RuntimeError("转角或停车未确认，未开始下一段")
        return turn.actual
