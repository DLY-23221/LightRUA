"""Local return observations. Does not own the route cursor or any actuator."""

import base64
import io
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fuse(guide, pose, hint, ranked, points):
    """Only support the next ordered mark when image and bearing agree."""
    target = guide.path[guide.target]
    out = dict(frame=target.id, status="路标未检出")
    if ranked:
        node, score = ranked[0]
        if node in guide.nodes() and math.isfinite(score):
            out.update(place=node, similarity=round(score, 3))
    for key, score, x in points:
        if key != target.id or not (0.5 < score <= 1 and 0 <= x <= 1):
            continue
        dx, dy = target.pose.x - pose.x, target.pose.y - pose.y
        front = math.cos(pose.yaw) * dx + math.sin(pose.yaw) * dy
        left = math.cos(pose.yaw) * dy - math.sin(pose.yaw) * dx
        angle = math.degrees(math.atan2(left, front))
        out["visibility"] = round(score, 3)
        if front <= 0 or abs(angle) >= 55:
            out["status"] = "朝向冲突，忽略投影"
        elif hint["near"]:
            out["status"] = "终点附近，仅核验地点"
        else:
            expected = "左" if angle > 12 else "右" if angle < -12 else "中"
            observed = "左" if x < 0.36 else "右" if x > 0.64 else "中"
            if expected == observed:
                out.update(side=observed, status="方向一致")
            else:
                out["status"] = "方位不一致，忽略投影"
        break
    return out


def window(guide):
    # Preserve outbound ordering. Re-encode only on changing the active window.
    end = min(len(guide.path), max(40, guide.target + 9))
    marks = guide.path[max(0, end - 40) : end]
    return marks if guide.forward else marks[::-1]


def _pack(image):
    return base64.b64encode(image).decode("ascii")


class RouteVision:
    """One CPU worker per mission, opened lazily at the first return stop."""

    def __init__(self):
        self.proc = self.channel = self.reader = None
        self.cached = None
        self.disabled = False

    def close(self):
        if self.reader:
            self.reader.close()
        if self.channel:
            self.channel.close()
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = self.reader = self.channel = self.cached = None

    def query(self, refs, jpeg):
        if not self.proc:
            self.channel, child = socket.socketpair()
            with child:
                self.proc = subprocess.Popen(
                    [HERE.parent / ".venv/bin/python", "-B", __file__],
                    stdin=child,
                    stdout=child,
                    cwd=HERE,
                    env=dict(
                        os.environ,
                        HF_HUB_OFFLINE="1",
                        CUDA_VISIBLE_DEVICES="",
                        OMP_NUM_THREADS="4",
                    ),
                )
            self.reader = self.channel.makefile("rb")
        keys = [k for k, _ in refs]
        self.channel.settimeout(25 if keys != self.cached else 4)
        request = dict(jpeg=_pack(jpeg), keys=keys)
        if self.cached != keys:
            request["images"] = [_pack(img) for _, img in refs]
        self.channel.sendall(json.dumps(request).encode() + b"\n")
        result = json.loads(self.reader.readline(65536))
        if result["keys"] != keys or len(result["points"]) != len(keys):
            raise ValueError("路标不匹配")
        self.cached = keys
        return result["points"]

    def observe(self, guide, pose, hint, ranked, refs, jpeg):
        started = time.monotonic()
        if not self.disabled:
            try:
                result = fuse(guide, pose, hint, ranked, self.query(refs, jpeg))
                return dict(result, ms=round((time.monotonic() - started) * 1000))
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                RuntimeError,
                subprocess.SubprocessError,
            ):
                self.disabled = True
                self.close()
        return dict(frame=hint["frame"], status="LoTIS 不可用，回退至原路线核验")


def serve():
    import torch
    from PIL import Image

    from replay_route import load_lotis

    def decode(value):
        return Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")

    os.nice(5)
    engine = load_lotis(os.getenv("DINOV3_WEIGHTS"))
    keys = encoding = None
    with torch.inference_mode():
        for line in sys.stdin.buffer:
            message = json.loads(line)
            if "images" in message:
                keys = message["keys"]
                if not 1 <= len(keys) <= 40 or len(keys) != len(message["images"]):
                    raise ValueError("路线长度错误")
                encoding = engine.encode_trajectory(
                    [decode(v) for v in message["images"]]
                )
            if keys != message["keys"]:
                raise ValueError("路线已切换")
            result = engine.localize(decode(message["jpeg"]), encoding)
            points = [
                [key, float(score), float(1 + coords[1]) / 2]
                for key, score, coords in zip(
                    keys, result.visibility, result.coords, strict=True
                )
            ]
            print(
                json.dumps(dict(keys=keys, points=points), allow_nan=False), flush=True
            )


if __name__ == "__main__":
    serve()
