"""Mission-scoped Open-RUA execution. AS2-W data stays on the owning thread."""

import math
import time
from dataclasses import dataclass
from threading import Lock

from uni_robot_agent.events import (
    AgentRunFinished,
    AgentRunStarted,
    EventBus,
    ToolExecution,
)
from uni_robot_agent.execution import create_executor
from uni_robot_agent.execution.scheduler import ToolExecutionPolicy
from uni_robot_agent.tools.toolkit import ActionOutcome, ToolDef, Toolkit, ToolOutput

from planner import local_plan, ordered_destinations
import front_recovery
from run_contracts import FrontInterrupted, ReplanRequired
from continuous_route import compile_route
from task_graph import CAPABILITIES, outcome
from recovery_plan import LABELS

READ = {
    "plan_mission": "分解指令",
    "observe_scene": "识别当前目标",
    "inspect_detail": "停稳后用实况全图和局部细节重新识别目标",
    "refresh_pose": "重取实况",
}
SKILLS = {
    **READ,
    "turn_relative": "按里程转向",
    "face_landmark": "面向已到访地标",
    "follow_person": "跟随目标",
    "navigate": "前往地标",
    "explore": "自主搜索",
    "route_follow": "沿地图导航",
    "move_to_view": "回到观察位",
    **LABELS,
}


@dataclass
class _Invocation:
    """Call-local state for Python inputs and output that never cross the wire."""

    name: str
    args: tuple
    value: object = None
    error: Exception | None = None
    interrupted: front_recovery.Incident | None = None


class MissionTools:
    """One foreground caller. Never enqueue a future velocity or expose SDK handles."""

    def __init__(self, run):
        self.run = run
        self.toolkit = Toolkit()
        self.toolkit.set_solved_fn(lambda: bool(run.j and run.j.done))
        policies = {}
        for name, title in SKILLS.items():
            spec = dict(
                name=name,
                description=title
                + (
                    f" | pre, effect, failure = {CAPABILITIES[name]}"
                    if name in CAPABILITIES
                    else ""
                ),
                input_schema=dict(
                    type="object", properties={}, additionalProperties=False
                ),
            )
            self.toolkit.register_tools(
                [
                    ToolDef(
                        name,
                        spec,
                        lambda n=name: self._dispatch(n),
                        readonly=name in READ,
                        provider_id="as2w",
                    )
                ]
            )
            policies[name] = ToolExecutionPolicy(
                resource_key="as2w",
                mutates_world=name not in READ,
                replan_observation=name == "refresh_pose",
            )
        self.executor = create_executor(
            "replanning",
            self.toolkit,
            policies,
            tool_return_mode="immediate",
            max_parallel=1,
        )
        self.bus = EventBus()
        self.bus.subscribe(self._log)
        self.toolkit.set_event_bus(self.bus)
        self.executor.bind_event_bus(self.bus)
        self._owner = Lock()
        self.pending = None
        self.snapshot = None

    def take_snapshot(self):
        sample, self.snapshot = self.snapshot, None
        return sample

    def begin(self, model):
        self.started = time.monotonic()
        self.bus.emit(
            AgentRunStarted(integration="as2w", agent_backend="python", model=model)
        )

    def end(self, normal):
        self.bus.emit(
            AgentRunFinished(
                success=normal,
                task_success=self.toolkit.task_succeeded(),
                tool_calls=self.toolkit.tool_execution_seq,
                steps=self.run.j.index if self.run.j else 0,
                elapsed_s=time.monotonic() - self.started,
            )
        )

    def _log(self, event):
        if isinstance(event, AgentRunStarted):
            self.run.record("rua_started", model=event.model, mode="replanning")
        if isinstance(event, AgentRunFinished):
            self.run.record(
                "rua_finished",
                calls=event.tool_calls,
                task_success=event.task_success,
                steps=event.steps,
                elapsed_s=round(event.elapsed_s, 2),
            )
        if isinstance(event, ToolExecution):
            self.run.record(
                "rua_tool",
                skill=event.tool_name,
                phase=event.phase,
                execution=event.execution_id,
                success=event.success,
            )

    def _invoke(self, name, args):
        r = self.run
        if name == "plan_mission":
            context, images = args
            if not r.picture_ids:
                translated = False

                def translate(text):
                    nonlocal translated
                    translated = True
                    return r.ask("translate_route", dict(instruction=text), [])[
                        "instruction"
                    ]

                route = compile_route(r.text, translate)
                if route:
                    return route, not translated
            steps = None if r.picture_ids else local_plan(r.text)
            if steps:
                return steps, True
            steps = r.ask("plan", context, images)["steps"]
            if not r.picture_ids and not context.get("saved_place"):
                steps = ordered_destinations(
                    r.text, steps, context.get("known_places", ())
                )
            return steps, False
        if name in LABELS:
            recovery, guide = args
            return recovery.perform(name, guide)
        if name in ("navigate", "explore", "route_follow"):
            return r.segment("vlnce", *args)
        if name == "observe_scene":
            return r.observe(*args)
        if name == "inspect_detail":
            dest, recheck, detail = args
            return r.observe(dest, recheck, detail=detail)
        if name in ("turn_relative", "face_landmark"):
            return r.execute_turn(*args)
        if name == "follow_person":
            return r.follow(*args)
        if name == "move_to_view":
            return r.move_to_view(*args)
        if name == "refresh_pose":
            frame = r.frame_after(*args)
            if not (math.isfinite(frame[0]) and frame[0] > args[0] and frame[1]):
                raise RuntimeError("未取得停车后的新画面")
            return frame
        raise RuntimeError("未注册技能")

    def _dispatch(self, name):
        call = self.pending
        if not call or call.name != name:
            return ToolOutput(
                success=False, error="unbound", extra={"no_execution": True}
            )
        self.pending = None
        try:
            self.run.check()
            before = getattr(self.run, "motion_serial", 0)
            in_flight = bool(getattr(self.run, "last_twist", None))
            try:
                call.value = self._invoke(name, call.args)
            except FrontInterrupted as error:
                if name in READ:
                    raise
                call.interrupted = front_recovery.settle(self.run, error, name)
                if not in_flight and self.run.motion_serial == before:
                    return ToolOutput(
                        success=False, error="no_execution", extra={"no_execution": True}
                    )
                return self._partial_motion()
            if name == "refresh_pose":
                return ToolOutput(extra=dict(snapshot_id=str(call.value[0])))
            state = outcome(name, call.value)
            if state == "complete":
                return ToolOutput()
            if state == "no_execution":
                return ToolOutput(
                    success=False, error="no_execution", extra={"no_execution": True}
                )
            return self._partial_motion()
        except Exception as error:
            call.error = error
            return ToolOutput(success=False, error=type(error).__name__)

    def _partial_motion(self):
        self.run.await_stop()
        self.run.check()
        if self.run.drive and self.run.c.motor is not None:
            with self.run.c.lock:
                self.run.check()
                self.run.c.motor.check()
                if (
                    self.run.c.motor.moving
                    or self.run.c.feedback.expected_stop is not None
                ):
                    raise RuntimeError("恢复动作尚未停车，不能继续调度")
        return ToolOutput(
            success=False,
            error="partial_motion",
            action=ActionOutcome(complete=False, executed="some", stopped=True),
        )

    def call(self, name, *args):
        # A consumed binding is not a completed call. Keep ownership until the
        # result, including any post-stop snapshot, has been acknowledged.
        if name not in SKILLS or not self._owner.acquire(blocking=False):
            raise RuntimeError("技能未注册或正在调度")
        try:
            self.snapshot = None
            return self._execute(name, args)
        finally:
            self.pending = None
            self._owner.release()

    def _execute(self, name, args):
        call = self.pending = _Invocation(name, args)
        output = self.executor.call(name, {}).output
        if call.error is not None:
            raise call.error
        if not output or (output.success and self.pending is not None):
            raise RuntimeError("Open-RUA 未返回执行回执")
        report = output.extra.get("replan")
        if report:
            self.run.record("rua_replan", skill=name, phase=report["phase"])
        declined = (
            not output.success
            and output.error == "no_execution"
            and output.extra.get("no_execution")
        )
        if declined:
            self.run.record("skill_declined", skill=name)
        # Even when the very first command was rejected and Open-RUA correctly
        # reports no execution, the sensor incident invalidates the old plan.
        if (declined and call.interrupted) or (
            output.error == "partial_motion"
            and report
            and report["phase"] == "observation_required"
        ):
            stamp, _ = self.run.frame()
            sample = self._execute("refresh_pose", (stamp,))
            if self.snapshot is not sample or sample is None:
                raise RuntimeError("缺少重规划观察回执")
            if call.interrupted:
                raise ReplanRequired(call.interrupted, self.take_snapshot())
        elif not output.success and not declined:
            raise RuntimeError("Open-RUA 未批准当前技能 · " + name)
        elif name == "refresh_pose":
            if (
                (report and report.get("phase") != "ready_to_replan")
                or (report or output.extra).get("snapshot_id") != str(call.value[0])
            ):
                raise RuntimeError("重规划回执与新画面不一致")
            self.snapshot = call.value
        return call.value

    def close(self):
        self.executor.close()
