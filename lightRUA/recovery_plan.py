"""Short-lived recovery skills. A normal navigation episode never calls these."""

import math
from dataclasses import dataclass

from odometry import wrap
from trail import Mark, Pose, ViewpointGuide

LABELS = {
    "restart_leg": "沿本段实走路线返回出发观察位",
    "retreat": "退至来路观察位",
    "scan_left": "左侧换视角",
    "scan_right": "右侧换视角",
}


def retreat_edge(points, pose):
    # Use only the most recent continuous part of the arrival track.
    length = 0
    last = pose
    for m in reversed(points):
        length += last.distance(m.pose)
        last = m.pose
        d = last.distance(pose)
        if length > 1.45 or length - d > 0.15:
            return
        if d >= 0.65:
            return ViewpointGuide([Mark(-1, pose, None), m])
        if d > 0.25 and m.node:
            return


@dataclass
class Recovery:
    run: object
    generation: int
    origin: Pose
    reason: str
    failure: str = ""
    scan_yaw: float | None = None

    def failed(self, reason):
        self.failure = reason
        return False

    def stage(self, name):
        r = self.run
        with r.c.lock:
            r.check()
            r.executive.state = "重规划 · " + name
            r.record("replan_action", action=name)
            r.mark("临时任务 · " + name)

    def current(self):
        r = self.run
        with r.c.lock:
            r.check()
            track = r.c.feedback.track
            if r.c.authorized and self.generation == track.generation and track.rows:
                return Pose.from_row(track.rows[-1])

    def face(self, yaw):
        r = self.run
        for _ in range(3):
            r.await_stop()
            pose = self.current()
            if not pose:
                return False
            delta = round(math.degrees(wrap(yaw - pose.yaw)))
            if abs(delta) <= 8:
                return True
            angle = max(-90, min(90, delta))
            stamp, image = r.frame()
            if not self.current():
                return self.failed("里程或授权已变化")
            r.record("pivot_plan", degrees=angle, stamp=stamp)
            # execute_turn rechecks current scene, pose, stopped feedback and authority.
            r.hint_pose = pose
            r.reference = image
            if not r.execute_turn(angle):
                return self.failed("视角或转向条件变化")
        return self.failed("未达到观察航向")

    def restart_leg(self, guide):
        # Follow a frozen copy. New samples recorded during retrace cannot
        # become additional targets. Never translate backwards on blind RGB.
        self.stage(LABELS["restart_leg"])
        r = self.run
        for mark in guide.path[1:]:
            pose = self.current()
            if not pose:
                return self.failed("回退里程失效")
            distance = pose.distance(mark.pose)
            if distance <= 0.40:
                continue
            if distance > 1.45:
                return self.failed("实走记录存在间隔，重新定位")
            yaw = math.atan2(mark.pose.y - pose.y, mark.pose.x - pose.x)
            if not self.face(yaw):
                return self.failed(self.failure or "未对准来路")
            pose = self.current()
            if not pose:
                return self.failed("回退姿态失效")
            edge = ViewpointGuide([Mark(-1, pose, None), mark])
            if not r.move_to_view(edge, pose, self.generation, *r.frame()):
                return self.failed("回退短段未执行")
            r.await_stop()
            after = self.current()
            if (
                not after
                or after.distance(mark.pose) > 0.40
                or after.distance(pose) < 0.05
            ):
                return self.failed("回退进度不足，保留原任务")
        return self.face(guide.path[-1].pose.yaw)

    def perform(self, choice, guide):
        r = self.run
        if choice == "restart_leg" and guide:
            return self.restart_leg(guide)
        if choice in ("scan_left", "scan_right"):
            self.stage(LABELS[choice])
            return self.face(
                (self.origin.yaw if self.scan_yaw is None else self.scan_yaw)
                + math.radians(35 if choice == "scan_left" else -35)
            )
        if choice != "retreat" or guide is None:
            return self.failed("没有可执行的恢复动作")
        self.stage("转向来路")
        p = guide.path[-1].pose
        if not self.face(math.atan2(p.y - self.origin.y, p.x - self.origin.x)):
            return False
        pose = self.current()
        if not pose or pose.distance(self.origin) > 0.15:
            return self.failed("转向后偏离恢复起点")
        self.stage("沿实走轨迹用 LightNav 返回观察位")
        stamp, image = r.frame()
        if not r.move_to_view(guide, pose, self.generation, stamp, image):
            return self.failed("未能执行来路短段，重新定位")
        r.await_stop()
        now = self.current()
        if not now or now.distance(p) > 0.4 or now.distance(self.origin) < 0.25:
            return self.failed("未到观察位或平移不足")
        self.stage("回看原任务方向")
        return self.face(self.origin.yaw)
