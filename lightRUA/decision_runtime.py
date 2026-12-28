"""One decision attempt owns its prompt, usage and writes.

The retry boundary follows LangGraph pregel/_retry.py: invalidate outstanding
writes on cancellation and start each retry with a fresh per-attempt context.
Only the owner may publish. The remote invocation never holds the control lock.
"""

import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass

import httpx
from jsonschema import ValidationError

import adapters
from navigation import landmark_goal, landmark_reference
from planner import InvalidDecision, Journey, model_for, target_key
from run_contracts import MissionDeferred


@dataclass(frozen=True)
class Owner:
    mission: tuple
    segment: tuple
    generation: int | None

    def stale(self, current):
        # A revoked worker must unwind silently. A still-active foreground
        # worker with a new odometry frame must run the link recovery path.
        if current and current.mission == self.mission and current.generation != self.generation:
            return MissionDeferred("里程参考系已变化，已丢弃旧画面决策")
        return InterruptedError()


@dataclass(frozen=True)
class Ports:
    """Capabilities borrowed for one request; none are carried into resume."""

    lock: AbstractContextManager
    owner: Callable[[], Owner | None]
    check: Callable
    spend: Callable
    publish: Callable
    record: Callable
    mark: Callable
    invoke: Callable
    journey: Callable[[], Journey | None]
    lookup: Callable
    related: Callable

    def validate(self, expected=None):
        owner = self.owner()
        if owner is None:
            raise InterruptedError()
        if expected is not None and owner != expected:
            raise expected.stale(owner) from None
        self.check()
        return owner


# Never echo untrusted extra keys or argument values in a corrective prompt.
_KNOWN = frozenset(
    """
exit_landmark bearing_deg identity sightings upcoming branches prior_sighting
map_hint past_sightings strategy locked_identity exit_path exit_evidence target_x
target_visible target_identity target_consistent near_ramp ramp_path ramp_evidence
clear_leg aim_x object_en reference_en instruction action scene evidence match
previous_place left_previous
""".split()
)
_SEMANTIC = {"observe", "inspect_endpoint", "inspect_arrival", "review"}
_TRACE = {
    "guide": "route",
    "candidates": "references",
    "retry": "relocalize",
    "execution": "execution",
    "localization": "localization",
    "map_hint": "map_hint",
    "prior_sighting": "prior_sighting",
    "locked_identity": "locked_identity",
}
_INVALID = (ValidationError, InvalidDecision)
_TRANSIENT = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
    httpx.ReadError,
)


def decision_error(name, exc):
    """Report field names, never values or the raw model response."""
    if isinstance(exc, InvalidDecision):
        return str(exc)
    field = ".".join(str(k) for k in exc.absolute_path) or name
    if exc.validator in ("required", "additionalProperties") and isinstance(exc.instance, dict):
        missing = [k for k in exc.schema.get("required", []) if k not in exc.instance]
        extra = [k for k in exc.instance if k not in exc.schema.get("properties", {})]
        issues = []
        if missing:
            issues.append("缺少字段 " + "、".join(missing))
        if extra:
            labels = sorted(_KNOWN.intersection(extra))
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


def ask(port, once, name, context, images):
    with port.lock:
        owner = port.validate()
        context, images = deepcopy(context), list(images)
    corrected = False
    for attempt in range(3):
        try:
            return once(name, context, images, _scope=owner)
        except _INVALID as exc:
            reason = decision_error(name, exc)
            with port.lock:
                port.validate(owner)
                if corrected or attempt == 2:
                    raise MissionDeferred(f"千问返回格式不合规 · {reason}，未采用该决策") from None
                port.mark(f"千问格式校验失败 · {reason}，停车重新请求")
            context["correction"] = (
                f"上次校验失败 {reason}。请重新返回完整工具参数，只填定义内的必填字段，不复制输入参照。字符串非空且简短，禁止猜测可通行性。"
            )
            corrected = True
        except _TRANSIENT as exc:
            reason = "响应超时" if isinstance(exc, httpx.ReadTimeout) else "连接失败"
            with port.lock:
                port.validate(owner)
                if attempt == 2:
                    raise MissionDeferred(
                        f"千问{reason} · 已尝试 3 次 · {type(exc).__name__}，请检查网络"
                    ) from None
                port.mark(f"千问{reason} · {type(exc).__name__} · 停车重试 {attempt + 1}/2")
            time.sleep(0.5 * (attempt + 1))
            with port.lock:
                port.validate(owner)
        except httpx.HTTPStatusError as exc:
            with port.lock:
                port.validate(owner)
            raise MissionDeferred(
                f"千问服务返回 HTTP {exc.response.status_code}，请检查接口权限或额度"
            ) from None
        except httpx.RequestError as exc:
            with port.lock:
                port.validate(owner)
            raise MissionDeferred(f"千问请求中断 · {type(exc).__name__}，请检查网络") from None


def _status(name, effort):
    if effort == "high":
        return "千问深度分析 · " + (
            "接近证据冲突" if name == "inspect_endpoint" else "原目标恢复方案"
        )
    return {"plan": "千问拆解任务", "translate_route": "千问翻译连续路线"}.get(name, "停车核验画面")


class Session:
    """Small resumable evidence and reasoning budget, no threads or client handles."""

    def __init__(self, old=None):
        self.calls_in_flight = {}
        self.thinking_used = deepcopy(old.thinking_used) if old else set()
        self.observations = deepcopy(old.observations) if old else deque(maxlen=4)
        self.latest = None

    def note(self, index, obs, conflict):
        if not obs.get("semantic") and not obs.get("endpoint"):
            return
        row = {"step": index, "state": "conflict" if conflict else "lost"}
        if not conflict and obs.get("target_visible") and obs.get("target_consistent"):
            row.update(state="seen", appearance=(obs.get("target_identity") or "")[:100])
        if not self.observations or self.observations[-1] != row:
            self.observations.append(row)

    def semantic(self, port, session):
        info = deepcopy(dict(session, observations=list(self.observations)))
        step = port.journey().current
        if (step["kind"] == "return" and info.get("home")
                and info.get("bound_destination") == info["home"]):
            # HOME is the capture position. A landmark in that image may be
            # metres away and its appearance belongs to another step.
            info["target"] = f"本次出发位置 · 地点 {info['home']}"
            info["observations"] = [
                row for row in info["observations"] if row["step"] == info.get("step")
            ]
            info["visited"] = [node for _, node in info.get("visited", ())]
            return info
        if step["kind"] not in ("go", "revisit"):
            return info
        goal = landmark_goal(step["goal"])
        ref = landmark_reference(goal)
        info["target"] = target_key(goal[ref.end() :] if ref else goal)
        if ref:
            info["selector"] = ref[0]
        obj = port.lookup(goal)
        if obj and not obj["review_flag"] and obj["visits"]:
            info["prior_instance"] = {
                "id": obj["id"],
                "aliases": obj["aliases"][-3:],
                "visits": obj["visits"],
            }
        elif ref:
            alternatives = port.related(info["target"])
            if alternatives:
                info["alternatives"] = deepcopy(alternatives)
        return info

    def _prompt(self, port, name, context):
        context = deepcopy(context)
        j = port.journey()
        if not j or j.done or name == "plan":
            return context
        if "session" not in context:
            context["session"] = {
                "step": j.index,
                "home": j.start,
                "last_verified": j.previous_place,
                "visited": deepcopy(j.visits[-6:]),
                "bound_destination": j.destination(),
            }
        if name not in _SEMANTIC:
            return context
        info = context["session"] = self.semantic(port, context["session"])
        if name == "observe" and info.get("target"):
            summary = info["target"]
            if context.get("locked_identity"):
                summary += " · 已绑定，按本体跟踪"
            elif info.get("selector"):
                summary += " · 首次消歧用" + info["selector"]
            if info.get("prior_instance"):
                summary += " · 已检索同场地实例"
            elif info.get("alternatives"):
                summary += " · 历史候选 " + str(len(info["alternatives"]))
            port.record("goal_context", summary=summary, observations=len(info["observations"]))
        return context

    def _reserve(self, port, name, context):
        j = port.journey()
        trigger = adapters.reasoning_trigger(name, context)
        key = (j.index if j else -1, trigger)
        if trigger and (key in self.thinking_used or (j and j.confirmed)):
            trigger = None
        effort = adapters.effort(name, context) if trigger else "none"
        model = model_for(name, context)
        count = port.spend(name)
        if trigger:
            self.thinking_used.add(key)
        call_id = self.latest = uuid.uuid4().hex
        self.calls_in_flight[call_id] = name
        request = {
            "call_id": call_id,
            "tool": name,
            "model": model,
            "effort": effort,
            "reasoning_trigger": trigger,
        }
        port.record("cloud_start", **request)
        if name != "review":
            port.mark(f"{_status(name, effort)} · 第 {count} 次请求 · {model}")
        return request

    def once(self, port, name, context, images, scope=None):
        with port.lock:
            owner = port.validate(scope)
            prompt = self._prompt(port, name, context)
            photos = list(images)
            trace = deepcopy({key: prompt.get(field) for key, field in _TRACE.items()})
            request = self._reserve(port, name, prompt)
        call_id = request["call_id"]
        started = time.monotonic()
        out = error = validation = None
        usage_token = adapters.usage.set(None)
        mode_token = adapters.fast_path.set(request["effort"] == "none")
        try:
            out = port.invoke(name, prompt, photos)
        except Exception as exc:
            error = type(exc).__name__
            if isinstance(exc, _INVALID):
                validation = decision_error(name, exc)
            raise
        finally:
            usage = adapters.usage.get()
            adapters.fast_path.reset(mode_token)
            adapters.usage.reset(usage_token)
            with port.lock:
                active = self.calls_in_flight.pop(call_id, None)
                current = port.owner()
                if not active or current != owner:
                    if active and current is not None:
                        port.record("cloud_cancel", call_id=call_id, tool=name)
                    raise owner.stale(current) from None
                ms = round(1000 * (time.monotonic() - started))
                port.record(
                    "cloud",
                    **request,
                    ms=ms,
                    usage=deepcopy(usage),
                    answer=deepcopy(out),
                    error=error,
                    validation=validation,
                    **trace,
                )
                port.publish(request, ms, self.latest == call_id)
                port.check()
        return out


def start_review(port, once, context, images):
    """One background look; its veto belongs only to the initiating segment."""
    owner = port.validate()
    veto = threading.Event()

    def review():
        try:
            answer = once("review", context, images, _scope=owner)
            rejected = answer["action"] != "continue"
        except Exception:  # noqa: BLE001 - all background errors request a foreground check
            rejected = True
        with port.lock:
            if rejected and port.owner() == owner:
                veto.set()

    worker = threading.Thread(target=review, daemon=True)
    worker.start()
    return worker, veto
