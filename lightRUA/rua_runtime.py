"""Mission-scoped Open-RUA execution. AS2-W data stays on the owning thread."""

import time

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
from continuous_route import compile_route
from task_graph import CAPABILITIES
from recovery_plan import LABELS

READ = {
    "plan_mission": "分解指令",
    "observe_scene": "识别当前目标",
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
        self.pending = None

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
        if name in ("turn_relative", "face_landmark"):
            return r.execute_turn(*args)
        if name == "follow_person":
            return r.follow(*args)
        if name == "move_to_view":
            return r.move_to_view(*args)
        if name == "refresh_pose":
            frame = r.frame_after(*args)
            if frame[0] <= args[0]:
                raise RuntimeError("未取得停车后的新画面")
            return frame
        raise RuntimeError("未注册技能")

    def _dispatch(self, name):
        # Non-serializable inputs (live frames, route, generation) are local
        # capabilities, bound once to a particular call by the task manager.
        if not self.pending or self.pending[0] != name:
            return ToolOutput(
                success=False, error="unbound", extra={"no_execution": True}
            )
        _, args = self.pending
        self.pending = None
        try:
            self.run.check()
            self.value = self._invoke(name, args)
            if name == "refresh_pose":
                return ToolOutput(extra=dict(snapshot_id=str(self.value[0])))
            failed = (
                name in LABELS and not self.value
            ) or self.value == "recheck_course"
            if failed:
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
            return ToolOutput()
        except Exception as error:
            self.error = error
            return ToolOutput(success=False, error=type(error).__name__)

    def call(self, name, *args):
        if name not in SKILLS or self.pending:
            raise RuntimeError("技能未注册或正在调度")
        self.pending = (name, args)
        self.error = self.value = None
        try:
            output = self.executor.call(name, {}).output
            if self.error is not None:
                raise self.error
            if not output:
                raise RuntimeError("Open-RUA 未返回执行回执")
            report = output.extra.get("replan")
            if report:
                self.run.record("rua_replan", skill=name, phase=report["phase"])
            value = self.value
            if (
                output.error == "partial_motion"
                and report
                and report["phase"] == "observation_required"
            ):
                # A failed attempt is never replayed. Only a different, post-stop
                # camera sample can admit the planner's next skill.
                stamp, _ = self.run.frame()
                self.call("refresh_pose", stamp)
            elif not output.success:
                raise RuntimeError("Open-RUA 未批准当前技能 · " + name)
            return value
        finally:
            self.pending = self.value = self.error = None

    def close(self):
        self.executor.close()
