"""Relative planar displacement from native AS2-W SportModeState (no lidar)."""

import json
import math
import os
import sys
import time
import uuid
from collections import deque
from datetime import datetime

TOPIC = "rt/lf/sportmodestate"
MAX_AGE = 0.20
TESTING = {"armed", "moving"}


def pose(q):
    w, x, y, z = q
    norm = math.hypot(*q)
    if not 0.9 <= norm <= 1.1:
        raise ValueError("无效 IMU 四元数")
    return math.atan2(2 * (w * z + x * y), norm**2 - 2 * (y * y + z * z))


def wrap(r):
    return math.atan2(math.sin(r), math.cos(r))


def sensor_fields(imu):
    # Extra training channels are optional. Ignore corrupt auxiliary values.
    out = {}
    for name, size in (("quaternion", 4), ("gyroscope", 3), ("accelerometer", 3)):
        values = getattr(imu, name, None)
        if (
            values is not None
            and len(values) == size
            and all(map(math.isfinite, values))
        ):
            out[name] = list(values)
    return out


def read(interface):
    from camera_bridge import initialize

    initialize(interface)
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    dp = DomainParticipant(0)
    reader = DataReader(dp, Topic(dp, TOPIC, SportModeState_))
    while True:
        for m in reader.take(8):
            info = m.sample_info
            if not info.valid_data:
                continue
            r = dict(
                t=time.monotonic(),
                source=info.source_timestamp,
                pub=info.publication_handle,
                x=m.position[0],
                y=m.position[1],
                yaw=pose(m.imu_state.quaternion),
                imu=sensor_fields(m.imu_state),
                speed=math.hypot(*m.velocity[:2]),
                omega=max(abs(m.imu_state.gyroscope[2]), abs(m.yaw_speed)),
                mode=m.mode,
                error=m.error_code,
            )
            print("SPORT", json.dumps(r, allow_nan=False), flush=True)
        time.sleep(0.005)


class Track:
    """Call under owner lock. Source time is only used for intervals."""

    def __init__(self, directory=None):
        self.directory = directory
        self.rows = deque(maxlen=30)
        # Only for grid recovery. Never used for freshness or control.
        self.route_tail = deque(maxlen=120)
        self.phase = "idle"
        self.reason = ""
        self.origin = None
        self.forward = self.side = self.turn = 0.0
        self.record = None
        self.fault = ""
        self.generation = 0
        self.last_sample = None
        self.invalid_generation = -1
        self.fault_age_ms = None

    def fail(self, reason):
        self.fault_age_ms = None
        self.generation += 1
        if reason not in (
            "里程断流",
            "里程连接已中断",
            "等待里程数据",
            "里程数据时间不连续",
        ):
            self.invalid_generation = self.generation
        self.rows.clear()
        self.route_tail.clear()
        self.fault = reason
        if self.phase in TESTING:
            self.abort(reason)

    def abort(self, reason):
        if self.phase in TESTING:
            self.phase = "failed"
            self.reason = reason
            self.save()

    def save(self):
        if not self.record:
            return
        self.record.update(
            phase=self.phase,
            reason=self.reason,
            forward=self.forward,
            side=self.side,
            turn=self.turn,
        )
        if self.directory:
            self.directory.mkdir(mode=0o700, exist_ok=True, parents=True)
            target = self.directory / (self.record["id"] + ".json")
            temp = target.with_suffix(".tmp")
            temp.write_text(
                json.dumps(self.record, ensure_ascii=False, allow_nan=False)
            )
            os.replace(temp, target)

    def bridges_gap(self, old):
        """Whether a brief data gap plausibly kept the odometry frame, never a motion lease."""
        if not old or not self.rows or old["mode"] != 3:
            return False
        first = self.rows[0]
        dt = first["t"] - old["t"]
        ds = (first["source"] - old["source"]) * 1e-9
        if not (0 < dt <= 0.5 and 0 < ds <= 0.5 and abs(dt - ds) < 0.1):
            return False
        return all(
            r["pub"] == old["pub"]
            and r["mode"] == 3
            and math.hypot(r["x"] - old["x"], r["y"] - old["y"]) <= 0.035 + 1.2 * ds
            and abs(wrap(r["yaw"] - old["yaw"])) <= 0.08 + 2 * ds
            for r in self.rows
        )

    def add(self, r):
        if (
            not all(
                math.isfinite(r[k])
                for k in ("t", "source", "pub", "x", "y", "speed", "omega", "yaw")
            )
            or min(r["pub"], r["source"]) <= 0
        ):
            return self.fail("无效里程反馈")
        if r["error"] or r["mode"] not in (2, 3):
            return self.fail(f"底盘模式 {r['mode']}，错误码 {r['error']}")
        if self.rows:
            old = self.rows[-1]
            dt = r["t"] - old["t"]
            ds = (r["source"] - old["source"]) * 1e-9
            if r["pub"] != old["pub"]:
                return self.fail("状态发布者改变")
            if ds == 0:
                return
            if not (0 < dt <= MAX_AGE and 0 < ds <= MAX_AGE and abs(dt - ds) < 0.1):
                return self.fail("里程数据时间不连续")
            if (
                math.hypot(r["x"] - old["x"], r["y"] - old["y"]) > 0.035 + 1.2 * ds
                or abs(wrap(r["yaw"] - old["yaw"])) > 0.08 + 2 * ds
            ):
                return self.fail("里程或朝向跳变")
        self.last_sample = r
        self.rows.append(r)
        self.route_tail.append(r)
        self.fault = ""
        if self.phase not in TESTING:
            return
        rec = self.record
        rec["samples"].append(r)
        start = self.origin
        dx, dy = r["x"] - start["x"], r["y"] - start["y"]
        a = start["yaw"]
        self.forward = math.cos(a) * dx + math.sin(a) * dy
        self.side = -math.sin(a) * dx + math.cos(a) * dy
        self.turn += math.degrees(wrap(r["yaw"] - rec["previous"]))
        rec["previous"] = r["yaw"]
        rec["peak_speed"] = max(rec["peak_speed"], r["speed"])
        if r["t"] - start["t"] > 180:
            return self.abort("记录超时")
        if self.phase == "armed" and (
            (math.hypot(dx, dy) > 0.04 and rec["peak_speed"] > 0.03)
            or (abs(self.turn) > 2 and r["omega"] > 0.07)
        ):
            self.phase = "moving"
        if self.phase == "moving" and self.still():
            self.phase = "stopped"
            self.reason = "已记录运动和再次静止，请现场确认"
            self.save()

    def still(self):
        if not self.rows:
            return False
        window = list(self.rows)[-16:]
        a, b = window[0], window[-1]
        if b["t"] - a["t"] < 0.60 or b["source"] - a["source"] < 600000000:
            return False
        return all(
            r["speed"] <= 0.025
            and r["omega"] <= 0.055
            and math.hypot(r["x"] - b["x"], r["y"] - b["y"]) <= 0.012
            for r in window
        )

    def view(self, now):
        row = self.rows[-1] if self.rows else None
        fresh = bool(row and 0 <= now - row["t"] <= MAX_AGE)
        span = row["t"] - self.rows[0]["t"] if row else 0
        return dict(
            cycle=self.phase == "stopped",
            fresh=fresh,
            still=fresh and self.still(),
            phase=self.phase,
            reason=self.reason,
            fault=self.fault,
            hz=round((len(self.rows) - 1) / span, 1) if span else 0,
            age_ms=round((now - row["t"]) * 1000) if row else None,
            speed=row["speed"] if fresh else None,
            mode=row["mode"] if fresh else None,
            forward=self.forward,
            side=self.side,
            turn=self.turn,
            id=self.record["id"] if self.record else None,
        )

    def check(self, now):
        if self.rows and now - self.rows[-1]["t"] > MAX_AGE:
            age_ms = round(1000 * (now - self.rows[-1]["t"]))
            self.fail("里程断流")
            self.fault_age_ms = age_ms

    def ready(self, now):
        return self.view(now)["still"] and all(
            r["mode"] == 3 for r in list(self.rows)[-16:]
        )

    def begin(self, now):
        if not self.view(now)["still"] or self.phase in TESTING:
            raise ValueError("请等机器狗静止且反馈稳定")
        self.phase = "armed"
        self.reason = ""
        self.forward = self.side = self.turn = 0.0
        self.origin = self.rows[-1]
        self.record = dict(
            id=uuid.uuid4().hex,
            started=datetime.now().astimezone().isoformat(),
            topic=TOPIC,
            kind="manual",
            samples=[self.origin],
            previous=self.origin["yaw"],
            peak_speed=0.0,
        )


if __name__ == "__main__":
    read(sys.argv[1])
