"""Explicit relative turns. AS2-W body yaw is positive counterclockwise."""

import math
import re
from dataclasses import dataclass

from odometry import wrap

_PREFIX = r"(?:请)?(?:先|然后|接着|再)?(?:原地)?(?:向|往)?"
_TURN = re.compile(
    _PREFIX + r"(?P<side>左|右)转(?:动|弯)?(?:一下)?"
    r"(?:(?P<angle>\d+(?:\.\d+)?|九十|四十五|一百八十)(?:度|°)?)?"
    r"(?:原地)?(?:(?:并|然后|之后|后|再)?(?:停下(?:来)?|停止|停车|停住|停稳))?"
)
_STOP = re.compile(r"(?:然后|再|并)?(?:停下(?:来)?|停止|停车|停住|停稳)")
_NUMBERS = {"九十": 90, "四十五": 45, "一百八十": 180}


def pure_turn(text):
    compact = re.sub(r"\s+", "", text).strip("，,。.!！")
    parts = re.split("[，,。；;]", compact)
    if len(parts) == 2 and _STOP.fullmatch(parts[1]):
        compact = parts[0]
    m = _TURN.fullmatch(compact)
    if not m:
        return None
    angle = m["angle"] or "90"
    degrees = float(_NUMBERS.get(angle, angle))
    if not 5 <= degrees <= 180:
        raise ValueError("原地转角需在 5 至 180 度之间")
    return dict(
        kind="turn",
        goal=f"原地{m['side']}转 {degrees:g}° 后停稳",
        degrees=degrees if m["side"] == "左" else -degrees,
    )


def _parts(text):
    # Only interpret explicit actions. A landmark on the right is not a turn.
    parts = re.split(
        r"[，,。；;！!]|(?:然后|接着)|(?<=[转度°])(?:后|并|再)?(?=走到|前进|去找|找到|寻找|搜索|向前|直走|走向|前往|去往)",
        text,
    )
    return [pure_turn(p) or p.strip() for p in parts if p.strip()]


def _sequence(parts):
    """Keep turn order and intervening travel, allowing multiple visual goals per leg."""
    sequence = []
    for part in parts:
        if isinstance(part, dict):
            sequence.append(part["degrees"])
        elif not sequence or (sequence[-1] is not None and not _STOP.fullmatch(part)):
            sequence.append(None)
    return sequence


_FACE = re.compile(
    r"(?P<home>(?:(?:回到|返回)(?:本次)?起点|回来))(?:处)?[，,。]?"
    r"(?:然后|之后|后|并|再|最后|原地|转向|停下|停稳|[，,])*"
    r"(?:面向|朝向)+(?:刚才|刚刚|之前|已|找到的|到过的|刚找到的|那个|那把)*"
    r"(?P<name>[\w一-龥]{1,48}?)(?:的)?(?:方位|方向)?(?:并|后|，)?(?:停下来|停下|停止|停稳|停车)?[。.!！]*$"
)


_INITIAL = re.compile(
    r"(?P<home>(?:(?:回到|返回)(?:本次)?起点|回来))(?:处)?(?:然后|之后|后|并|再|最后|原地|停下|停稳|[，,。])*"
    r"(?:以|回到|恢复到|恢复|转回|保持|面向|朝向|调整到|转到)?(?:最初|初始|出发(?:时)?|起始|原来)(?:的)?"
    r"(?:朝向|方向|航向)(?:并|后|，)?(?:停下来|停下|停止|停稳|停车)?[。.!！]*$"
)


def initial_request(text):
    return _INITIAL.search(re.sub(r"\s+", "", text))


def face_request(text):
    return _FACE.search(re.sub(r"\s+", "", text))


def missing_final_heading(events):
    """Flag legacy completion claims lacking a terminal bearing check."""
    return bool(
        events
        and events[-1].get("kind") == "finish"
        and events[-1].get("message", "").startswith(("各段已完成", "各段已通过"))
        and (
            initial_request(events[0].get("text", ""))
            or face_request(events[0].get("text", ""))
        )
        and not any(e.get("kind") == "face_verified" for e in events)
    )


def _bind_face(text, result):
    initial = initial_request(text)
    request = initial or face_request(text)
    if not request:
        return result
    home = next(
        (i for i in reversed(range(len(result))) if result[i]["kind"] == "return"), None
    )
    if initial:
        if home is None or any(
            s["kind"] != "go"
            or not re.search(
                r"(?:初始|起始|出发(?:时)?|最初|原来)(?:的)?(?:朝向|方向|航向)",
                s["goal"],
            )
            for s in result[home + 1 :]
        ):
            raise ValueError("返程与初始朝向拆解不一致，未执行")
        return [
            *result[:home],
            dict(kind="return", goal=request["home"]),
            dict(
                kind="face",
                initial=True,
                target="初始朝向",
                goal="原地恢复出发时的朝向并停稳",
            ),
        ]
    name = request["name"]
    if home is None or any(
        s["kind"] != "go"
        or not re.search("面向|朝向", s["goal"])
        or name not in s["goal"]
        for s in result[home + 1 :]
    ):
        raise ValueError("返程和最终朝向拆解不一致，未执行")
    matches = [s for s in result[:home] if s["kind"] == "go" and name in s["goal"]]
    if len(matches) != 1:
        raise ValueError("无法唯一确定返程后要面向的已访问地标，未执行")
    return [
        *result[:home],
        dict(kind="return", goal=request["home"]),
        dict(kind="face", goal=f"原地面向{name}并停稳", target=matches[0]["goal"]),
    ]


def compile_turns(text, steps):
    """Cross-check the planner against the original commands, including merged go steps."""
    for step in steps:
        if step["kind"] == "help":
            return [step]
    if steps and steps[0].get("native_instruction"):
        return _bind_face(text, steps)
    source = _parts(text)
    result = []
    for step in steps:
        parts = _parts(step["goal"]) if step["kind"] == "go" else []
        if not any(isinstance(p, dict) for p in parts):
            if (
                result
                and result[-1]["kind"] == "turn"
                and step["kind"] == "go"
                and _STOP.fullmatch(step["goal"])
            ):
                continue
            result.append(step)
            continue
        for part in parts:
            if isinstance(part, dict):
                result.append(part)
            elif not _STOP.fullmatch(part):
                result.append(dict(kind="go", goal=part))
    planned = [s if s["kind"] == "turn" else s["goal"] for s in result]
    if any(isinstance(p, dict) for p in source + planned) and _sequence(
        source
    ) != _sequence(planned):
        raise ValueError("任务拆解与明确转向不一致，未执行")
    return _bind_face(text, result)


@dataclass
class Turn:
    degrees: float
    previous: float
    generation: int
    actual: float = 0.0

    def update(self, yaw):
        self.actual += math.degrees(wrap(yaw - self.previous))
        self.previous = yaw
        progress = self.actual if self.degrees > 0 else -self.actual
        if progress < -5:
            raise RuntimeError("实测转向反向，已终止")
        remaining = abs(self.degrees) - progress
        if remaining <= min(3, abs(self.degrees) * 0.15):
            return 0.0
        # Nominal LightNav 0.3 pace, easing out near the target. Never reverse.
        rate = min(0.3 * math.pi, max(0.17, 2.2 * math.radians(remaining)))
        return math.copysign(rate, self.degrees)
