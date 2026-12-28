"""Local camera capture, exclusive LightNav process and navigation sessions."""

import base64
import io
import json
import math
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from navtrace import decode
from near_field import Monitor
from PIL import Image
from websockets.protocol import State
from websockets.sync.client import connect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SDK = Path(os.environ.get("LIGHTRUA_SDK_PYTHON", ROOT / ".venv-sdk/bin/python"))
INTERFACE = os.environ.get("LIGHTRUA_INTERFACE", "enp129s0")
URL = "ws://127.0.0.1:8050"


def terminate(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Camera:
    def __init__(self):
        self.lock = threading.RLock()
        self.proc = None
        self.frames = deque(maxlen=12)
        self.proximity = None
        self.error = ""

    def put(self, stamp, jpeg, *, source=None):
        if (
            not (0 <= time.monotonic() - stamp < 0.75)
            or len(jpeg) > 2**21
            or not jpeg.startswith(b"\xff\xd8")
            or not jpeg.endswith(b"\xff\xd9")
        ):
            raise ValueError("无效或过期画面")
        with Image.open(io.BytesIO(jpeg)) as im:
            if im.width * im.height > 4096 * 2160 or im.format != "JPEG":
                raise ValueError("无效画面")
            im.load()
        with self.lock:
            if source is not None and self.proc is not source:
                return
            if self.frames and self.frames[-1][0] >= stamp:
                raise ValueError("相机时间异常")
            self.frames.append((stamp, jpeg))
            if self.proximity:
                self.proximity.submit(stamp, jpeg)

    def latest(self):
        with self.lock:
            if not self.frames or time.monotonic() - self.frames[-1][0] > 0.75:
                raise RuntimeError(self.error or "没有新鲜画面，请检查相机")
            return self.frames[-1]

    def start(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            self.frames.clear()
            self.error = ""
            self.proc = subprocess.Popen(
                [SDK, "-B", HERE / "camera_bridge.py", INTERFACE],
                stdout=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
            )
            if self.proximity:
                self.proximity.close()
            self.proximity = Monitor()
            self.proximity.start()
            threading.Thread(target=self.read, args=(self.proc,), daemon=True).start()

    def read(self, p):
        try:
            for line in p.stdout:
                if not line.startswith(b"FRAME "):
                    continue
                _, stamp, b = line.strip().split()
                with self.lock:
                    if self.proc is not p:
                        return
                self.put(float(stamp), base64.b64decode(b, validate=True), source=p)
        except (OSError, ValueError):
            pass
        finally:
            p.stdout.close()
            with self.lock:
                current = self.proc is p
                if current:
                    self.error = "相机中断，请检查 " + INTERFACE + " 与机器狗连接"
                    self.frames.clear()
                    self.proc = None
                    if self.proximity:
                        self.proximity.close()
            # Retire readings before waiting on the SDK. An old reader must
            # never close a newly attached camera or its depth monitor.
            if current:
                terminate(p)

    def close(self):
        with self.lock:
            if self.proximity:
                self.proximity.close()
            p, self.proc = self.proc, None
            self.frames.clear()
            self.error = ""
        terminate(p)


def embodiment(task):
    model = ROOT / "LightNav-0.5/checkpoints/LightNav-0.5"
    profile = json.loads((model / "eval_config.json").read_text())["tasks"][
        "trackvla" if task == "tracking" else task
    ]
    body = profile["embodiment"].copy()
    body.update(radius_m=math.hypot(0.721, 0.493) / 2, height_m=0.521)
    if task == "tracking":
        stats = json.loads(
            (
                model / profile["action_tokenizer"]["bundle_path"] / "manifest.json"
            ).read_text()
        )["stats"]
        body["max_lin_vel_mps"] = float(stats["prior_v_max_quantiles"]["1"])
    return body


def sample_history(frames, prev, stamp, *, stationary=False):
    """Cover the gap at up to 10 Hz instead of keeping a burst at the end."""
    valid = [f for f in frames if max(prev, stamp - 0.75) < f[0] < stamp]
    limit = min(4, max(1, round((stamp - prev) * 10) - 1))
    if stationary:
        limit = 1
    if len(valid) <= limit:
        return valid
    targets = [prev + (stamp - prev) * (i + 1) / (limit + 1) for i in range(limit)]
    chosen = set()
    for t in targets:
        chosen.add(min(range(len(valid)), key=lambda i: abs(valid[i][0] - t)))
    return [valid[i] for i in sorted(chosen)]


class Navigator:
    def __init__(self, task):
        self.ws = connect(
            URL, proxy=None, compression=None, open_timeout=3, close_timeout=0.5
        )
        self.seq = 0
        self.task = task
        try:
            info = self.call("login", clientId="lightRUA")
            if info["task"] != task:
                raise RuntimeError("8050 已有其他模式，请关闭外部 LightNav 后重试")
            self.horizon = info["horizon"]
            self.dt = info["waypoint_dt_s"]
            if self.dt != 0.1 or self.horizon != 10:
                raise ValueError("模型时序不匹配")
            self.call("reset", camera="pinhole", embodiment=embodiment(task))
        except Exception:
            self.close()
            raise

    @property
    def alive(self):
        return self.ws.state is State.OPEN

    def close(self):
        self.ws.close()

    def call(self, action, **data):
        self.ws.send(json.dumps(dict(action=action, data=data)))
        r = json.loads(self.ws.recv(timeout=8))
        if r["action"] != action or r["data"]["rc"] != 0:
            raise ValueError("服务响应异常")
        return r["data"]

    def history(self, images, check):
        # Server processes requests in socket order. These calls only append
        # observations. Drain and validate all ACKs before any inference.
        if len(images) > 4:
            raise ValueError("历史帧过多")
        for offset, jpeg in enumerate(images):
            check()
            data = dict(
                seq=self.seq + offset,
                image=base64.b64encode(jpeg).decode(),
                instruction="",
            )
            self.ws.send(json.dumps(dict(action="next", data=data)))
        for offset in range(len(images)):
            check()
            ack = json.loads(self.ws.recv(timeout=8))
            if (
                ack["action"] != "next"
                or ack["data"]["rc"] != 0
                or ack["data"]["seq"] != self.seq + offset
            ):
                raise ValueError("历史帧响应异常")
        self.seq += len(images)

    def step(self, jpeg, instruction):
        d = self.call(
            "next",
            seq=self.seq,
            image=base64.b64encode(jpeg).decode(),
            instruction=instruction,
        )
        if d["seq"] != self.seq:
            raise ValueError("错序")
        self.seq += 1
        if not instruction:
            return
        if type(d["stop"]) is not bool:
            raise ValueError("STOP 标志错误")
        speed = [0, 0, 0]
        points = None
        diag = decode(d)
        stop = d["stop"] or diag["apos_state"] in ("stop", "wait")
        if not stop:
            points = d["actions"]["actions"]
            if len(points) != self.horizon or any(
                len(row) != 3 or not all(math.isfinite(k) for k in row)
                for row in points
            ):
                raise ValueError("无效轨迹")
            # First absolute waypoint is already relative to current pose.
            speed = [round(0.3 * v / self.dt, 4) for v in points[0]]
        return dict(
            stop=stop,
            model_stop=d["stop"],
            waypoints=points,
            **diag,
            speed=speed,
            ms=round(d.get("latency_ms", 0)),
        )


def stop_evidence(prediction):
    """Preserve raw decoder output, including missing predictions at local boundaries."""
    pred = prediction or {}
    return dict(
        model_stop=pred.get("model_stop"),
        stop_intent=pred.get("apos_state"),
        effective_stop=pred.get("stop", False),
    )


class Engines:
    """Switch only our own child. Never terminate an external server."""

    def __init__(self):
        self.proc = None
        self.task = None
        self.lock = threading.RLock()

    def close(self):
        with self.lock:
            terminate(self.proc)
            self.proc = self.task = None

    def open(self, task, valid):
        def connect_current(proc):
            # Login and reset can outlive the worker that requested them.
            nav = Navigator(task)
            if not valid() or self.proc is not proc:
                nav.close()
                raise RuntimeError("已取消")
            return nav

        with self.lock:
            if not valid():
                raise RuntimeError("已取消")
            if self.proc and self.task != task:
                self.close()
            if self.proc and self.proc.poll() is not None:
                self.close()
            if not self.proc:
                try:
                    return connect_current(None)
                except ConnectionRefusedError:
                    if not valid():
                        raise RuntimeError("已取消") from None
                self.proc = subprocess.Popen(
                    [
                        ROOT / ".venv/bin/python",
                        "-B",
                        ROOT / "serve_lightnav.py",
                        "--task",
                        task,
                    ],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                )
                self.task = task
            proc = self.proc
        for _ in range(300):
            if not valid() or self.proc is not proc:
                raise RuntimeError("已取消")
            if proc.poll() is not None:
                raise RuntimeError("LightNav 启动失败，请检查显存与日志")
            try:
                return connect_current(proc)
            except ConnectionRefusedError:
                time.sleep(1)
        raise RuntimeError("LightNav 启动超过 5 分钟")
