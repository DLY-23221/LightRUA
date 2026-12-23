"""SDK subprocess -> console feedback. All mutations use the Live lock."""

import json
import math
import threading
import time
from collections import deque

from odometry import TESTING, Track
from streams import HERE, INTERFACE, SDK, subprocess, terminate


class Feedback:
    def __init__(self, lock, directory=None):
        self.lock = lock
        self.track = Track(directory)
        self.proc = None
        self.trip = None
        self.expected_stop = None
        self.motion_seen = False
        self.command_since = None
        # A reader must keep taking timestamped samples while the UI or map
        # holds the control lock. Only the lock owner may consume the FIFO.
        self.pending = deque()

    def drain(self, now):
        while self.pending:
            proc, r = self.pending[0]
            if proc is self.proc and r["t"] > now:
                break
            self.pending.popleft()
            if proc is not self.proc:
                continue
            self.track.add(r)
            if (
                self.command_since is not None
                and r["t"] >= self.command_since
                and (r["speed"] > 0.03 or r["omega"] > 0.07)
            ):
                self.motion_seen = True

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.track.fail("等待里程数据")
        self.proc = subprocess.Popen(
            [SDK, "-B", HERE / "odometry.py", INTERFACE],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        )
        threading.Thread(target=self.read, args=(self.proc,), daemon=True).start()

    def read(self, p):
        try:
            for line in p.stdout:
                if not line.startswith(b"SPORT "):
                    continue
                r = json.loads(line[6:])
                if self.proc is not p:
                    return
                self.pending.append((p, r))
                if self.lock.acquire(blocking=False):
                    try:
                        self.drain(time.monotonic())
                    finally:
                        self.lock.release()
        except (OSError, ValueError, KeyError, TypeError):
            pass
        finally:
            p.stdout.close()
            with self.lock:
                if self.proc is p:
                    self.proc = None
                    self.track.fail("里程连接已中断")

    def close(self):
        proc, self.proc = self.proc, None
        self.trip = None
        self.track.fail("里程已断开")
        if proc:
            proc.terminate()
            threading.Thread(target=terminate, args=(proc,), daemon=True).start()

    def begin_drive(self):
        if self.expected_stop is not None:
            raise ValueError("停车尚未核验")
        if self.track.phase in TESTING or not self.track.ready(time.monotonic()):
            raise ValueError("请先连接里程，等待模式 3 且保持静止，并结束遥控记录")
        self.trip = self.track.generation
        self.expected_stop = self.command_since = None
        self.motion_seen = False

    def guard(self, now):
        self.drain(now)
        tr = self.track
        if (
            self.trip is None
            or self.trip != tr.generation
            or not tr.view(now)["fresh"]
            or tr.rows[-1]["mode"] != 3
        ):
            raise RuntimeError("里程过期、模式改变或状态异常，请接管")
        if (
            self.command_since is not None
            and now - self.command_since > 1.5
            and not self.motion_seen
        ):
            raise RuntimeError("有指令但未观察到运动，请检查底盘")

    def sending(self, now, speed):
        self.guard(now)
        if self.expected_stop is not None:
            raise RuntimeError("停车尚未核验")
        if self.command_since is None:
            self.track.begin(now)
            self.track.record["kind"] = "sdk"
            self.command_since = now
            self.motion_seen = False
        record = self.track.record
        record["peak_yaw_request"] = max(
            record.get("peak_yaw_request", 0), abs(speed[2])
        )
        record["peak_request"] = max(
            record.get("peak_request", 0), math.hypot(*speed[:2])
        )

    def stopped_command(self):
        if self.command_since is not None:
            self.expected_stop = time.monotonic()
            self.command_since = None
            if self.track.record and self.track.record["kind"] == "sdk":
                self.track.record["stop_requested"] = self.expected_stop
                if self.track.phase not in TESTING:
                    self.track.save()

    def check(self, now):
        self.drain(now)
        self.track.check(now)
        if self.expected_stop is None:
            return
        if now - self.expected_stop >= 0.8 and self.track.view(now)["still"]:
            self.expected_stop = None
            if self.track.phase in TESTING:
                self.track.abort("未观察到明确运动，反馈已静止")
            if self.track.record and self.track.record["kind"] == "sdk":
                self.track.record["still_confirmed"] = now
                self.track.save()
        elif now - self.expected_stop > 3:
            self.expected_stop = None
            raise RuntimeError("未能核实停车，请立即用遥控器接管")

    def snapshot(self):
        record = self.track.record or {}
        return dict(
            **self.track.view(time.monotonic()),
            kind=record.get("kind"),
            peak_request=record.get("peak_request"),
            peak_speed=record.get("peak_speed"),
            connected=self.proc is not None,
            verifying=self.expected_stop is not None,
        )
