"""Mission runner. A fresh turn owns its observations. Only LoopState crosses turns."""

import math
import re
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable

import boundary
import front_recovery
import instance
import intent
import route_recovery
import task_graph
from navigation import approach_angle, departure_angle, landmark_goal
from planner import Journey
from run_contracts import NEW_VIEW, MissionDeferred, ReplanRequired
from trail import Mark, Pose
from turns import compile_turns, pure_turn


class Next(Enum):
    OBSERVE = auto()


@dataclass(slots=True)
class LoopState:
    retries: int = 0
    recheck: str | None = None
    search_review: tuple | None = None
    detail: tuple | None = None
    reviewed: tuple | None = None
    change_at: tuple[int, int, Pose] | None = None


@dataclass(slots=True)
class Turn:
    loop: LoopState
    different: Callable
    kind: str = ""
    dest: int | None = None
    resolution: dict | None = None
    returning: Mark | None = None
    changed_sector: bool = False
    issue: str | None = None
    action: str = ""
    jpeg: bytes = b""
    obs: dict | None = None
    match: int | None = None
    stamp: float = 0
    result: object = None


def execute(run, different):
    if run.drive and run.c.trial_only:
        return run.short_trial()
    error = initialize(run)
    if error:
        return error
    loop = LoopState()
    history = front_recovery.History()
    while not run.j.done:
        turn = Turn(loop, different)
        try:
            for stage in STAGES:
                outcome = stage(run, turn)
                if outcome is Next.OBSERVE:
                    break
                if outcome is not None:
                    return outcome
        except ReplanRequired as event:
            try:
                update = front_recovery.replan(run, event, history)
            except MissionDeferred as exc:
                incident = event.incident
                run.record(
                    "front_deferred", reason=str(exc),
                    stamp=incident.trip.stamp, skill=incident.skill,
                )
                raise
            loop = LoopState(recheck=update or None, change_at=history.change_at)
    return summary(run)


def initialize(run):
    c = run.c
    if run.j is None:
        try:
            direct = pure_turn(run.text)
        except ValueError as exc:
            return str(exc)
        if direct:
            run.j = Journey([direct], None)
    if run.j is None:
        with c.lock:
            run.check()
            known = c.db.known_places(run.site, run.text)
        context = dict(
            instruction=run.text,
            capabilities=list(task_graph.CAPABILITIES),
        )
        if known:
            context["known_places"] = known
        # A named final revisit must survive interruption and a change of start pose.
        target = re.search(
            r"(?:^|然后|最后|再|[，,。])\s*(?:重访|回到|返回|回去到)地点\s*[#＃]?\s*(\d+)\s*(?:并|后)?(?:停下|停车|停止)?(?:[，,。]\s*注意[^，,。]*)?[。.!！\s]*$",
            run.text,
        )
        images = [run.frame()[1]]
        if run.picture_ids:
            with c.lock:
                run.check()
                names = {n["id"]: n["name"] for n in c.db.view(run.site)["nodes"]}
                if any(k not in names for k in run.picture_ids):
                    return "当前场地没有该地点编号，请检查地点记忆"
                if len(run.picture_ids) > 5:
                    return "请将引用的地点分成每次最多五个"
                context["references"] = [
                    dict(id=k, scene=names[k]) for k in run.picture_ids
                ]
                images.extend(c.db.photo(run.site, k) for k in run.picture_ids)
        if target:
            node = int(target[1])
            context["saved_place"] = dict(id=node, scene=names[node])
        steps, local = run.tools.call("plan_mission", context, images)
        try:
            steps = compile_turns(run.text, steps)
        except ValueError as exc:
            return str(exc)
        if local:
            with c.lock:
                run.check()
                run.telemetry.cloud["local_plan"] = True
                run.record("local_plan", steps=steps)
                run.mark(f"本机拆解 · {len(steps)} 段")
        if any(s["kind"] in ("follow", "recall") for s in steps[:-1]):
            return "持续跟随请放在任务最后"
        # Planning may normalize a verb phrase to the landmark name. Keep
        # explicit search intent attached to its landmark across the round trip.
        for step in steps:
            if step["kind"] == "go" and re.search(
                r"(?:寻找|找|搜索|探索|查找|find|explore)[^，。；,;]{0,10}"
                + re.escape(step["goal"]),
                run.text,
                re.I,
            ):
                step["explore"] = True
        if (
            len(steps) == 1
            and steps[0]["kind"] in ("go", "revisit")
            and intent.recent_target(run.text)
        ):
            steps[0] = dict(kind="revisit", goal=run.text)
        run.j = Journey(steps, None)
        if target and steps[-1]["kind"] in {"go", "return", "revisit"}:
            if target.start() > 0 and len(steps) == 1:
                return "未拆出重访前的独立步骤，请核对任务"
            goal = f"重访地点 {node} · {names[node][:90]}"
            steps[-1] = dict(kind="revisit", goal=goal)
            run.j.saved[goal] = node
    j = run.j
    run.record("task_graph", nodes=task_graph.graph(j), resume=j.index)
    with c.lock:
        run.check()
        run.telemetry.steps = deepcopy(j.steps)
        run.telemetry.index = j.index
        j.confirmed = None


def summary(run):
    j = run.j
    if run.drive and j.steps[-1]["kind"] == "face":
        if j.steps[-1].get("initial"):
            return "各段已完成 · 已核对出发航向并停稳"
        return "各段已完成 · 已按地标估计方位核对末段航向并停稳"
    if run.drive and any(step["kind"] == "turn" for step in j.steps):
        return "各段已完成 · 转向已通过航向与停车核验"
    return "各段已通过视觉核验" if run.drive else "各段观察已核验 · 预览无运动"


def begin_step(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    book = run.executive.branches
    run.check()
    turn.kind = j.current["kind"]
    run.bind_step()
    if ex.step != j.index:
        if not run.continuation or run.continuation.verified_next != j.index:
            run.close_continuation()
        run.visual_hint = None
        run.hint_pose = run.observation_pose = run.observation_rgb = None
        run.visual_leg = False
        ex.enter(j.index, j.current)
        run.memory.clear()
        run.block_candidate = None
        run.record("step", goal=j.current["goal"], **ex.context())
        run.mark(
            f"第 {j.index + 1}/{len(j.steps)} 段 · {ex.mode} · {j.current['goal']}"
        )
    if turn.kind in ("turn", "face"):
        if not run.drive:
            return "只读预览 · " + j.current["goal"] + "，不下发动作"
        run.tools.call(ex.skill)
        turn.loop.retries, turn.loop.recheck = 0, None
        return Next.OBSERVE
    if turn.kind == "help":
        return "请补充信息 · " + j.current["goal"]
    if turn.kind == "recall" and not run.person:
        if not c.first:
            return "本次会话暂无原目标参照"
        run.person = deepcopy(c.first)
        run.tracking_first = run.drive
        run.search_phase = "A"
    turn.dest = book.returning.node if book.returning else j.destination()
    if run.search_phase == "B":
        turn.dest = run.person["last"]
    run.await_stop()
    if j.current.get("native_instruction") and not j.current.get("dispatched"):
        ex.state = "连续导航"
        skill = run.tree.choose(j.index, route=False, visible=True)
        if not skill:
            return "连续导航技能不可用"
        run.visual_leg = True
        run.record(
            "skill_plan",
            skill=skill,
            plan=run.tree.board.plan,
            continuous=True,
        )
        result = run.tree.execute(
            j.index,
            lambda name: run.tools.call(name, j.current["native_instruction"]),
        )
        if result == "flank_review":
            run.await_stop()
            run.close_continuation()
            run.inspect_flank()
        if (
            run.sent
            or run.stops
            or task_graph.interrupted(result)
            or j.current.get("dispatched")
        ):
            j.current["dispatched"] = True
            run.checkpoint()
            turn.loop.recheck = "连续路线已结束，仅核对末站，不重复先前途经动作"
        else:
            turn.loop.retries += 1
            if turn.loop.retries >= 3:
                return "连续路线未启动，请检查模型与最新画面"
        return Next.OBSERVE


def observe_step(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    book = run.executive.branches
    if run.stops >= 3 and not turn.loop.recheck:
        turn.loop.recheck = "LightNav 连续 STOP，核验是否确实到达"
    ex.state = "恢复" if turn.loop.recheck else "核验" if j.confirmed else "定位"
    if turn.loop.detail:
        skill = run.tree.choose(
            j.index, recovery=("inspect_detail",), allowed=("inspect_detail",)
        )
        if skill != "inspect_detail":
            return "近处局部核验技能不可用，已停车保留进度"
        run.record("skill_plan", skill=skill, plan=run.tree.board.plan)
        data = run.tree.execute(
            j.index,
            lambda name: run.tools.call(
                name, turn.dest, turn.loop.recheck, turn.loop.detail
            ),
        )
        turn.loop.detail = None
        aligned = bool(data and data[0]["action"] == "arrived")
        run.record(
            "endpoint_recovery",
            result="aligned" if aligned else "unresolved",
            report_id=(run.handoff.report or {}).get("report_id"),
            stamp=data[1] if data else None,
        )
        if not data:
            return "近景复核画面变化，已停车保留进度"
    else:
        data = run.tools.call("observe_scene", turn.dest, turn.loop.recheck)
    if not data:
        return Next.OBSERVE
    turn.obs, turn.stamp, turn.jpeg = data
    turn.resolution = run.handoff.resolve(
        run.bind_step(),
        turn.stamp,
        turn.obs,
        conflict=bool(
            turn.obs.get("identity_conflict")
            or run.diagnostics.get("instance_conflict")
        ),
    )
    if turn.resolution:
        run.record("execution_resolution", **turn.resolution)
    turn.dest = run.person["last"] if run.search_phase == "B" else j.destination()
    turn.returning = book.returning
    if turn.returning:
        turn.dest = turn.returning.node
    turn.action = turn.obs["action"]
    turn.changed_sector = turn.loop.search_review == (
        j.index,
        c.feedback.track.generation,
    )
    turn.loop.search_review = None


def handle_conflict(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    if (
        turn.obs.get("appearance_dispute")
        and turn.kind == "go"
        and run.drive
        and c.authorized
        and not j.confirmed
        and not run.parked_goal()
    ):
        if not ex.retries["实例侧视"]:
            ex.retries["实例侧视"] += 1
            degrees = 15 if turn.obs["target_x"] <= 500 else -15
            run.record("instance_look", stamp=turn.stamp, degrees=degrees)
            run.mark("同视角连续匹配冲突，调整视角找回原目标")
            run.tools.call("turn_relative", degrees)
            turn.loop.retries, turn.loop.recheck = 0, None
            return Next.OBSERVE
        turn.loop.retries = 2
    if (
        turn.obs.get("entry_uncertain")
        and turn.kind == "go"
        and run.drive
        and c.authorized
    ):
        # Preserve STOP across the inspection pivot. Never forward
        # the old search instruction while examining this threshold.
        tries = (
            ex.retries["入口侧视"]
            if run.entry_probe
            and run.entry_probe[:2] == (j.index, c.feedback.track.generation)
            else 0
        )
        if tries >= 2:
            update = run.recover_plan(
                turn.obs,
                turn.stamp,
                turn.jpeg,
                "入口多个视角仍无法辨认，寻找其他观察位置",
            )
            if update:
                turn.loop.retries, turn.loop.recheck = 0, update
                return Next.OBSERVE
            run.checkpoint()
            return "入口身份仍不明确，暂无其他可用观察位置，已保留进度"
        xs = [x for x in turn.obs.get("branches", []) if 180 <= x <= 820]
        x = turn.obs.get("target_x", 500)
        if x == 500 and xs:
            x = min(xs, key=lambda v: abs(v - 500))
        degrees = (18 if x <= 500 else -18) if tries == 0 else -2 * run.entry_probe[-1]
        ex.retries["入口侧视"] = tries + 1
        run.entry_probe = (
            j.index,
            c.feedback.track.generation,
            run.hint_pose,
            degrees,
        )
        run.record("entry_look", stamp=turn.stamp, degrees=degrees)
        run.mark("调整视角，观察入口与室内布局")
        run.tools.call("turn_relative", degrees)
        turn.loop.retries, turn.loop.recheck = 0, None
        return Next.OBSERVE
    if (
        turn.kind == "go"
        and run.drive
        and not turn.dest
        and not run.trail.active
        and run.sent
        and run.stops
        and not run.parked_goal()
        and run.goal_estimate.disagrees(
            (j.index, c.feedback.track.generation, j.current["goal"]),
            run.hint_pose,
            turn.obs,
        )
    ):
        run.record(
            "endpoint_direction_conflict",
            stamp=turn.stamp,
            xy=run.goal_estimate.xy,
            target_x=turn.obs["target_x"],
        )
        run.mark("停车后远处候选与近处地标方位冲突，先找回原目标")
        updated = run.look_from_memory(turn.obs, turn.stamp, turn.jpeg)
        if updated:
            turn.loop.retries, turn.loop.recheck = 0, updated
            return Next.OBSERVE
        return "未找回原地标，已停车，未切换到远处候选"


def recovery_focus(run, turn):
    """Only reframe using a current pixel. No archived crop can identify a new object."""
    x = turn.obs.get("registered_x")
    if not x and run.park_scale and run.growth:
        component = run.growth.stop_component(turn.jpeg)
        if component:
            x = round(component[0] / 0.384)
    if (
        not x
        and turn.obs.get("split_observation")
        and turn.obs.get("target_consistent")
    ):
        x = turn.obs.get("target_x")
    return x if x and 0 < x < 1000 else None


def review_stop(run, turn):
    j = run.j
    ex = run.executive
    if run.parked_goal() and turn.action != "arrived":
        # Parked recovery may choose a different observation, never an unverified translation.
        measured = bool(j.confirmed and run.local_range_stamp == j.confirmed[1])
        j.confirmed = run.endpoint_pending = None
        if turn.loop.reviewed == run.park_check:
            if turn.obs.get("target_consistent") and turn.obs.get("split_observation"):
                return "已识别原目标，缺少停靠距离依据，本段未完成"
            return "停靠证据不足，本段未完成"
        if not run.hint_pose or not turn.obs.get("endpoint"):
            return "缺少停靠位姿或当前观测，本段未完成"
        focus = recovery_focus(run, turn)
        if measured and not focus:
            # A cloud retry cannot recreate lost geometry or repair a spatial
            # contradiction. Never downgrade a measured stop to a semantic one.
            run.record(
                "endpoint_geometry_lost",
                stamp=turn.stamp,
                report_id=(run.handoff.report or {}).get("report_id"),
            )
            return "停靠配准丢失或位置冲突，本段未完成"
        turn.loop.reviewed = run.park_check
        turn.loop.detail = (turn.stamp, run.hint_pose, run.park_check[1], focus)
        run.record(
            "endpoint_recovery",
            report_id=(run.handoff.report or {}).get("report_id"),
            result="planned",
            skill="inspect_detail",
            stamp=turn.stamp,
            view="crop" if focus else "full",
        )
        run.mark(
            "按跟踪区域重新辨认原目标" if focus else "用完整前视画面重新定位原目标"
        )
        turn.loop.recheck = NEW_VIEW
        return Next.OBSERVE
    if turn.action == "ambiguous" and turn.obs.get("distance_turn"):
        # The two observations found the same object off-centre.
        # Keep the parent leg, do not scan away or visit the previous node.
        ex.retries["近景对准"] += 1
        run.reference = turn.jpeg
        run.record(
            "distance_align",
            degrees=turn.obs["distance_turn"],
            target_x=turn.obs["target_x"],
        )
        run.mark("距离判断不一致，先对准当前地标重新取景")
        run.tools.call("turn_relative", turn.obs["distance_turn"])
        turn.loop.retries, turn.loop.recheck = 0, None
        return Next.OBSERVE
    if (
        turn.action == "ambiguous"
        and turn.obs.get("distance_conflict")
        and turn.loop.retries >= 1
    ):
        # A second consistent detection with unresolved range cannot
        # justify a blind scan away from an object or a route restart.
        turn.loop.recheck = run.wait_for_scene(
            turn.jpeg, "目标仍可见，距离判断不一致，保留当前地标"
        )
        if not turn.loop.recheck:
            return "未核实当前地标距离，任务未完成"
        turn.loop.retries = 0
        return Next.OBSERVE


def resolve_block(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    book = run.executive.branches
    if turn.returning and turn.action == "blocked":
        turn.loop.recheck = run.wait_for_scene(turn.jpeg, "路口回退通道受阻")
        if turn.loop.recheck:
            turn.loop.retries = 0
            return Next.OBSERVE
        return "路口回退通道受阻，已保留进度"
    if (
        turn.action == "blocked"
        and ex.mode == "Explore"
        and run.drive
        and c.authorized
        and ex.previous
    ):
        j.confirmed = None
        if (
            not run.block_candidate
            or run.block_candidate[0] != "dead_end"
            or turn.stamp <= run.block_candidate[1]
        ):
            run.block_candidate = ("dead_end", turn.stamp)
            turn.loop.recheck = "请根据新画面复核是否确实没有剩余的可通行分支。"
            return Next.OBSERVE
        run.block_candidate = None
        fork = book.fallback(run.trail.points, ex.previous)
        if not fork or book.recoveries >= 4:
            updated = run.recover_plan(
                turn.obs, turn.stamp, turn.jpeg, "探索受阻且暂无已知分支"
            )
            if updated:
                turn.loop.retries, turn.loop.recheck = 0, updated
                return Next.OBSERVE
            turn.loop.recheck = run.wait_for_scene(turn.jpeg, "暂无可验证的探索分支")
            if turn.loop.recheck:
                turn.loop.retries = 0
                return Next.OBSERVE
            return "暂无可验证的探索分支，已保留进度"
        if not run.return_to_fork(fork, "dead_end"):
            return "缺少连续可用的回退路线，已保留任务进度"
        turn.loop.retries, turn.loop.recheck = 0, None
        return Next.OBSERVE
    if turn.action == "blocked":
        j.confirmed = None
        edge = (
            (run.here, run.observed_path[0]) if run.here and run.observed_path else None
        )
        if (
            not edge
            or turn.obs["match"] != run.here
            or not run.drive
            or not c.authorized
            or not turn.dest
        ):
            updated = run.look_from_memory(turn.obs, turn.stamp, turn.jpeg)
            if updated:
                turn.loop.retries, turn.loop.recheck = 0, updated
                return Next.OBSERVE
            updated = run.recover_plan(turn.obs, turn.stamp, turn.jpeg, "前方受阻")
            if updated:
                turn.loop.retries, turn.loop.recheck = 0, updated
                return Next.OBSERVE
            if not ex.recover("通路受阻"):
                turn.loop.recheck = run.wait_for_scene(
                    turn.jpeg, "通路受阻，未能确认替代路线"
                )
                if turn.loop.recheck:
                    turn.loop.retries = 0
                    return Next.OBSERVE
                return "通路受阻，未能确认替代路线"
            turn.loop.recheck = "当前通路受阻。原地复核，若存在可见且可通行的其他方向则重新规划，禁止重复原路。"
            return Next.OBSERVE
        if (
            not run.block_candidate
            or run.block_candidate[0] != edge
            or turn.stamp <= run.block_candidate[1]
        ):
            run.block_candidate = (edge, turn.stamp)
            turn.loop.recheck = "再次核实当前地点与下一站之间是否确实不能通过。"
            return Next.OBSERVE
        with c.lock:
            run.check()
            c.db.block(run.site, *edge, run.trail.id)
            alternate = c.db.path(run.site, run.here, turn.dest)
            run.record("blocked", edge=edge, alternate=alternate)
            run.trail.active = None
            run.hint = run.telemetry.guidance = None
        run.block_candidate = None
        if not alternate:
            turn.loop.recheck = run.wait_for_scene(
                turn.jpeg, "通路受阻，无其他已知路线"
            )
            if turn.loop.recheck:
                turn.loop.retries = 0
                return Next.OBSERVE
            return "通路受阻，无其他已知路线"
        turn.loop.recheck = "已标注不可通行路段，改走备选路线。核对新的下一站。"
        run.mark("已切换备选路线 · " + " → ".join(map(str, alternate)))
        return Next.OBSERVE


def assess_route(run, turn):
    import route_alignment

    c = run.c
    j = run.j
    ex = run.executive
    run.block_candidate = None
    guide = run.trail.active
    if (
        guide
        and run.hint
        and run.drive
        and turn.kind in ("return", "revisit")
        and turn.action in ("relocalize", "align", "navigate")
        and route_alignment.needs_recovery(guide, run.hint)
    ):
        turn.obs["route_alignment"] = "stalled"
        turn.issue = route_alignment.STALLED
        turn.loop.retries = 2
        run.location_candidate = j.confirmed = None
        return
    if (
        turn.action == "align"
        and guide
        and run.hint
        and run.hint["can_align"]
        and run.drive
    ):
        j.confirmed = None
        run.reference = turn.jpeg
        route_alignment.align(run, turn.stamp)
        turn.loop.retries, turn.loop.recheck = 0, None
        return Next.OBSERVE
    if turn.kind in ("follow", "recall") and run.search_phase != "B":
        if turn.action in ("help", "ambiguous"):
            return "目标未确定，任务未完成 · " + turn.obs["evidence"]
        run.reference = turn.jpeg
        result = run.tools.call("follow_person", turn.obs, turn.jpeg)
        if result:
            return result
        return Next.OBSERVE
    with c.lock:
        run.check()
        turn.match = turn.obs["match"]
        turn.issue = run.observation_issue(turn.obs, turn.dest, turn.stamp, turn.jpeg)
        if (
            not turn.issue
            and turn.action == "navigate"
            and (
                run.stops >= 3
                or (
                    run.stops >= 2
                    and turn.obs.get("semantic")
                    and not run.sent
                    and turn.kind == "go"
                )
            )
        ):
            turn.issue = "连续 STOP 后仍未确认到达，需重新定位"
            turn.loop.retries = 2
        if (
            not turn.issue
            and turn.action == "navigate"
            and turn.dest
            and not run.trail.active
            and ex.retries["跨任务定位"] >= 2
        ):
            prev = run.location_candidate
            if (not run.here or turn.match and turn.match != run.here) and (
                not prev
                or prev[0] != turn.match
                or turn.stamp <= prev[1]
                or turn.different(prev[2], turn.jpeg)
            ):
                turn.issue = "未能稳定匹配历史地点"
                turn.loop.retries = 2
        if turn.issue:
            run.location_candidate = None
            j.confirmed = None


def recover(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    if turn.issue and run.parked_goal():
        return "近处核验冲突，已停车，任务未完成 · " + turn.issue
    if turn.issue and turn.obs.get("route_alignment") == "stalled" and run.drive:
        update = route_recovery.recover(run, turn.stamp, pivot=True)
        turn.loop.retries, turn.loop.recheck = 0, update
        return Next.OBSERVE
    # Check remembered viewpoints before unconstrained exploration.
    if (
        not turn.issue
        and turn.action == "navigate"
        and turn.kind == "go"
        and turn.obs.get("target_visible") is False
        and not run.trail.active
    ):
        updated = run.recover_view(turn.obs, turn.stamp, turn.jpeg)
        if updated:
            turn.loop.retries, turn.loop.recheck = 0, updated
            return Next.OBSERVE
        lost_search = (
            run.sent
            and run.stops
            and not ex.landmark.identity
            and turn.obs.get("semantic")
            and not turn.dest
            and not run.short_forward()
            and not j.current.get("native_instruction")
        )
        if turn.changed_sector and run.recover_fork(turn.obs, turn.resolution):
            turn.loop.retries, turn.loop.recheck = 0, None
            return Next.OBSERVE
        if (turn.changed_sector or lost_search) and run.drive and c.authorized:
            turn.issue = (
                "改变方向后仍未找到目标，优先观察未搜索区域"
                if turn.changed_sector
                else "搜索停车后未发现目标，重新选择观察位置"
            )
            run.location_candidate = j.confirmed = None
    # Never hold the controller lock while waiting for a frame, API or motor.
    if turn.issue:
        if (
            not turn.obs.get("target_visible")
            or turn.obs.get("corridor_issue")
            or (turn.action == "navigate" and ex.exit_landmark and not ex.pending_aim)
        ) and (turn.action in ("help", "ambiguous") or turn.loop.retries >= 1):
            updated = run.recover_view(turn.obs, turn.stamp, turn.jpeg)
            if updated:
                turn.loop.retries, turn.loop.recheck = 0, updated
                return Next.OBSERVE
        if (
            (
                turn.obs.get("semantic")
                and turn.kind == "go"
                and not j.confirmed
                and (not turn.obs.get("target_visible") or "重叠" in turn.issue)
            )
            or (
                run.drive
                and c.authorized
                and turn.obs.get("arrival_edge")
                and not j.confirmed
            )
            or turn.loop.retries >= 2
            or (
                run.stops
                and run.sent
                and turn.action in ("help", "ambiguous")
                and run.endpoint_checks
            )
        ):
            updated = run.recover_plan(turn.obs, turn.stamp, turn.jpeg, turn.issue)
            if updated:
                turn.loop.retries, turn.loop.recheck = 0, updated
                return Next.OBSERVE
            if turn.obs.get("arrival_edge") and turn.loop.retries < 2:
                # No authorized view change was executed. Keep the
                # established fresh-frame retry path for this case.
                turn.loop.retries += 1
                turn.loop.recheck = turn.issue
                return Next.OBSERVE
            turn.loop.recheck = run.wait_for_scene(turn.jpeg, turn.issue)
            if not turn.loop.recheck:
                return "自动复核仍不确定，任务未完成 · " + turn.issue
            turn.loop.retries = 0
            return Next.OBSERVE
        turn.loop.retries += 1
        turn.loop.recheck = turn.issue
        run.mark(f"停车自动复核 {turn.loop.retries}/2 · {turn.issue}")
        return Next.OBSERVE


def localize(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    book = run.executive.branches
    run.check()
    if (
        turn.kind == "go"
        and not turn.returning
        and turn.action in ("navigate", "arrived")
        and "target_identity" in turn.obs
        and not turn.obs.get("entry_from_history")
    ):
        if (
            run.drive
            and run.hint_pose
            and turn.obs.get("target_visible")
            and "target_x" in turn.obs
            and not turn.obs.get("endpoint")
        ):
            ray = (
                run.site,
                run.trail.id,
                j.index,
                landmark_goal(j.current["goal"]),
                turn.stamp,
                run.hint_pose,
                turn.obs["target_x"],
            )
            if c.authorized:
                c.db.spatial.note(*ray)
            else:
                run.pending_rays.append((c.feedback.track.generation, ray))
        ex.landmark.accept(
            turn.obs, run.hint_pose, c.feedback.track.generation, turn.jpeg
        )
        run.instance_seed = None
        if (
            turn.action == "navigate"
            and turn.obs.get("target_visible")
            and turn.obs.get("target_consistent")
            and not run.trail.active
        ):
            box = instance.pixel_box(
                turn.obs.get("target_box"), turn.obs.get("target_x")
            )
            if box:
                run.instance_seed = (
                    j.index,
                    c.feedback.track.generation,
                    box,
                )
        if turn.obs.get("endpoint") and turn.obs["action"] == "arrived":
            # A cropped base still leaves the obstacle alongside us.
            ex.landmark.arrival_ray = ex.landmark.last_ray
        if turn.obs.get("target_visible"):
            run.record(
                "landmark_lock",
                identity=ex.landmark.identity,
                base_y=turn.obs["base_y"],
                target_x=turn.obs["target_x"],
                interval=ex.landmark.interval,
                stamp=turn.stamp,
            )
            run.review_ref = ex.landmark.photo
    if (
        turn.dest
        and not run.trail.active
        and turn.action == "navigate"
        and (not run.here or turn.match and turn.match != run.here)
    ):
        # Never act on the direction inferred before a route was selected.
        prev = run.location_candidate
        run.location_candidate = (turn.match, turn.stamp, turn.jpeg)
        if (
            not prev
            or prev[0] != turn.match
            or turn.stamp <= prev[1]
            or turn.different(prev[2], turn.jpeg)
        ):
            ex.recover("跨任务定位")
            turn.loop.recheck = "重新定位当前地点，暂不移动"
            run.mark(turn.loop.recheck)
            return Next.OBSERVE
        if run.sent and run.here:
            run.remember(turn.stamp, turn.jpeg, "passage", turn.match)
        run.here = run.telemetry.current = turn.match
        j.start = j.start or turn.match
        run.sent = False
        ex.retries.pop("跨任务定位", None)
        ex.seen_goal = False
        ex.pending_aim = None
        run.memory.clear()
        run.location_candidate = None
        run.record("localized", node=turn.match)
        run.checkpoint()
        turn.loop.retries, turn.loop.recheck = 0, None
        return Next.OBSERVE
    run.location_candidate = None
    run.reference = turn.jpeg
    if (
        turn.action == "navigate"
        and run.trail.active
        and turn.match
        and turn.match != turn.dest
    ):
        close = any(
            m.node == turn.match and run.hint_pose.distance(m.pose) <= 0.8
            for m in run.trail.active.path
        )
        if close:
            run.remember(turn.stamp, turn.jpeg, "passage", turn.match)
    if turn.action == "arrived" and turn.dest and not j.confirmed:
        if turn.returning or run.search_phase == "B":
            # Temporary routing can legitimately revisit the previous
            # station. Validate a second frame without advancing Journey.
            j.confirmed = (turn.match, turn.stamp)
            run.mark("等待另一帧核对路口" if turn.returning else "等待另一帧核对目击点")
            return Next.OBSERVE
        # Don't commit a return edge or change the route on a single match.
        j.confirm(turn.match, turn.stamp)
        run.mark("等待另一帧独立核验")
        return Next.OBSERVE
    if turn.action == "arrived" and turn.returning:
        run.trail.rejoin(turn.returning, run.hint_pose)
        run.here = run.telemetry.current = turn.returning.node
        run.record("rejoin", node=turn.returning.node, frame=turn.returning.id)
        book.rejoin(run.trail.points)
        run.handoff.missed_sectors = 0
        j.confirmed = None
        run.telemetry.guidance = run.hint = None
        run.sent = False
        run.stops = ex.alignments = 0
        run.memory.clear()
        run.mark("已回到路口，继续原搜索任务")
        turn.loop.retries, turn.loop.recheck = 0, None
        return Next.OBSERVE


def commit_visit(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    if turn.action == "arrived" and turn.kind == "go":
        if (
            not j.confirmed
            and run.endpoint_pending
            and run.endpoint_pending.first_stamp == turn.stamp
            and run.sent
            and not turn.match
        ):
            # First view is provisional. Do not create a node or link
            # until the next independent observation agrees.
            j.confirmed = (None, turn.stamp)
            run.mark("等待新画面确认目标连续性")
            return Next.OBSERVE
        if j.confirmed and not turn.match:
            # Two independent arrivals at a stable stop; no historical ID required.
            turn.match = j.confirmed[0]
            run.mark("两帧均已到达，沿用本次停车点")
        elif (run.sent or run.departed_after_scan()) and turn.match == run.here:
            # A broad landmark may still look familiar after approaching it.
            # Preserve the departure photo and the route back to it.
            turn.match = 0
    turn.match = boundary.arrived_node(
        turn.action, turn.match, turn.dest, run.trail.active
    )
    if turn.match:
        if run.sent and run.here and not run.trail.active:
            c.db.link(run.site, run.here, turn.match)
        run.here = turn.match
    elif not run.here or (
        (
            run.sent
            or (
                turn.action == "arrived"
                and turn.kind == "go"
                and run.departed_after_scan()
            )
        )
        and not run.trail.active
        and not turn.dest
    ):
        run.here = c.db.save(run.site, turn.obs["scene"], turn.jpeg, run.here)
        if j.confirmed and j.confirmed[0] is None and turn.obs.get("endpoint"):
            j.confirmed = (run.here, j.confirmed[1])
    if not j.start:
        j.start = run.here
        run.checkpoint()
    run.telemetry.current = run.here
    run.sent = False
    if run.search_phase == "B" and turn.match == turn.dest:
        turn.loop.retries, turn.loop.recheck = 0, None
        run.stops = 0
        j.confirmed = None
        run.search_phase = "near"
        run.sweeps = 0
        return Next.OBSERVE
    if turn.action == "arrived" and run.search_phase != "B":
        if j.confirmed:
            run.remember(*run.frame(), "place", run.here)
        if j.confirm(run.here, turn.stamp):
            turn.loop.retries, turn.loop.recheck = 0, None
            if turn.kind == "go":
                label = ex.landmark.arrival_label or ex.landmark.goal_en
                if label:
                    j.descriptions[run.here] = label
                c.db.label(
                    run.site,
                    run.here,
                    landmark_goal(j.steps[j.index - 1]["goal"]),
                )
            run.stops = 0
            final = run.handoff.commit(run.handoff.active, run.here)
            if final:
                run.record("execution_commit", **final)
            run.record(
                "verified",
                task_kind=turn.kind,
                node=run.here,
                goal=j.steps[j.index - 1]["goal"],
                completed=j.index,
            )
            run.telemetry.index = j.index
            run.checkpoint()
            leg = run.continuation
            if (
                turn.kind == "go"
                and not j.done
                and j.current["kind"] == "go"
                and leg
                and leg.key[0] == j.index - 1
                and leg.key[2] == "go"
                and leg.nav
                and leg.nav.alive
                and c.authorized
            ):
                leg.verified_next = j.index
            run.mark("双帧核验通过 · " + j.steps[j.index - 1]["goal"])
        else:
            run.mark("等待另一帧独立核验")
        return Next.OBSERVE
    j.confirmed = None
    if turn.action != "navigate":
        return "未能确认下一段路线"
    if (
        run.drive
        and ex.mode == "Explore"
        and not turn.returning
        and ex.previous
        and "aim_x" in turn.obs
        and not turn.obs["target_visible"]
    ):
        run.waiting_fork = (
            run.here,
            ex.previous,
            [turn.obs["aim_x"], *turn.obs.get("branches", [])],
        )
    else:
        run.waiting_fork = None
    turn.loop.retries, turn.loop.recheck = 0, None


def change_approach(run, turn):
    """Give endpoint checks and route acquisition priority over a new manoeuvre."""
    pending, turn.loop.change_at = turn.loop.change_at, None
    if not pending or turn.kind != "go" or turn.action != "navigate":
        return
    index, generation, origin = pending
    c = run.c
    with c.lock:
        run.check()
        if run.j.index != index or run.trail.active or run.parked_goal():
            return
        track = c.feedback.track
        now = run.clock.monotonic()
        if (
            not run.drive or not c.authorized or c.worker is not run
            or generation != track.generation or not track.ready(now)
            or c.feedback.expected_stop is not None or not c.motor or c.motor.moving
        ):
            raise MissionDeferred("重选接近方式前任务或停车反馈已改变")
        if origin.distance(Pose.from_row(track.rows[-1])) >= 0.4:
            return
        live = run.front_reading(now)
        if not live or live.level != "open":
            raise MissionDeferred("重选接近方式时近场状态已改变")
        run.record("approach_switch", stamp=turn.stamp, pose=vars(origin))
    # Run the skill inside the normal stage loop. A second interrupt can
    # unwind the recovery itself and still belongs to the same supervisor.
    reason = "同一位置反复制动，切换观察位"
    changed = run.recover_plan(turn.obs, turn.stamp, turn.jpeg, reason)
    if not changed:
        changed = run.wait_for_scene(turn.jpeg, reason, visible=turn.obs.get("target_visible"))
    if not changed:
        raise MissionDeferred("连续制动后已尝试可用观察位，保留当前目标")
    turn.loop.retries, turn.loop.recheck = 0, changed
    return Next.OBSERVE


def orient(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    run.visual_leg = turn.kind in ("go", "revisit") and "aim_x" in turn.obs
    if (
        run.drive
        and run.visual_leg
        and turn.kind == "go"
        and turn.obs.get("semantic")
        and j.previous_place is not None
        and ex.exit_landmark
        and not run.trail.active
        and not ex.translation_requested
        and not ex.alignments
    ):
        generation = c.feedback.track.generation
        old = ex.exit_bearing(run.hint_pose, generation)
        hint = run.map_hint(run.hint_pose, generation) or {}
        angle = departure_angle(turn.obs, old, hint.get("bearing_deg"))
        if angle:
            ex.alignments += 1
            ex.state = "对准下一站"
            run.record(
                "departure_align",
                degrees=angle,
                aim_x=turn.obs["aim_x"],
                target_x=turn.obs.get("target_x"),
                map_deg=hint.get("bearing_deg"),
                previous_deg=round(math.degrees(old), 1),
            )
            run.mark("换站先对准可见目标，停稳后启动本段导航")
            run.tools.call("turn_relative", angle)
            return Next.OBSERVE
    if run.visual_leg and not turn.obs.get("semantic"):
        angle = approach_angle(turn.obs["aim_x"])
        # At a station change the preceding object may still occupy
        # the first step of an otherwise open arc. Face the exit first.
        leaving = (
            turn.kind == "go"
            and j.previous_place is not None
            and (ex.exit_landmark is not None or not ex.translation_requested)
        )
        if angle and (
            leaving
            or abs(angle) >= 18
            or not turn.obs.get("target_visible")
            or run.trail.active
        ):
            if not run.drive:
                return f"只读预览 · 需先原地{'左' if angle > 0 else '右'}转约 {abs(angle)}° 再观察，未下发动作"
            if ex.alignments >= 2:
                turn.loop.recheck = run.wait_for_scene(turn.jpeg, "未能对准地标通路")
                if turn.loop.recheck:
                    turn.loop.retries = 0
                    return Next.OBSERVE
                return "未能对准地标通路，任务未完成"
            ex.alignments += 1
            ex.state = "对准通路"
            if leaving:
                run.record(
                    "departure_align",
                    degrees=angle,
                    aim_x=turn.obs["aim_x"],
                    target_x=turn.obs.get("target_x"),
                )
                run.mark("换站先原地对准通路，停稳后重新看图")
            run.tools.call("turn_relative", angle)
            return Next.OBSERVE


def dispatch(run, turn):
    j = run.j
    ex = run.executive
    ex.state = "执行"
    run.final_origin = None
    if (
        run.drive
        and turn.kind == "revisit"
        and turn.dest
        and run.trail.active
        and run.hint_pose
        and not run.search_phase
        and not turn.returning
    ):
        specific = boundary.final_instruction(
            run.hint, turn.dest, turn.obs, j.descriptions.get(turn.dest)
        )
        if specific:
            turn.obs = dict(turn.obs, instruction=specific)
            run.final_origin = run.hint_pose
            run.record("bound_approach", node=turn.dest, instruction=specific)
    route = bool(turn.dest or run.trail.active)
    resume = (
        turn.resolution
        and turn.resolution["next_skill"] == "navigate"
        and not route
        and turn.action == "navigate"
        and turn.obs.get("target_visible")
        and turn.obs.get("target_consistent")
    )
    skill = run.tree.choose(
        j.index,
        route=route,
        visible=bool(
            resume
            or (ex.mode != "Explore" and turn.obs.get("target_visible") is not False)
        ),
        prepared={"navigate": ["navigate"]} if resume else run.prepared_plans(),
    )
    if resume and run.tree.used_plan:
        run.record("plan_resumed", report_id=turn.resolution["report_id"], skill=skill)
    elif run.tree.used_plan:
        run.record("decision_prepared", skill=skill, plan=run.tree.board.plan)
    if not skill:
        return "没有满足前置条件的导航技能"
    run.record("skill_plan", skill=skill, plan=run.tree.board.plan)
    if turn.obs.get("distance_approach"):
        ex.retries["近景接近"] += 1
        run.record(
            "distance_approach",
            target_x=turn.obs["target_x"],
            box=turn.obs["target_box"],
        )
        run.mark("当前地标居中，仍有间隔，交给 LightNav 接近")
    run.prepare_approach(turn.obs)
    turn.result = run.tree.execute(
        j.index, lambda name: run.tools.call(name, turn.obs["instruction"])
    )
    if turn.result == "flank_review":
        run.await_stop()
        run.close_continuation()
        run.inspect_flank()
        turn.loop.retries, turn.loop.recheck = 0, NEW_VIEW
        return Next.OBSERVE


def assess_motion(run, turn):
    c = run.c
    j = run.j
    ex = run.executive
    if run.final_origin and run.final_rechecks.get(j.index, 0) >= 2:
        return "重访末段连续偏离绑定目标，已停车保留进度"
    if run.approach_due:
        run.approach_due = False
        run.observe_approach()
        turn.loop.retries, turn.loop.recheck = 0, NEW_VIEW
        return Next.OBSERVE
    if run.route_failure():
        turn.result = "recheck_course"
    if run.sent:
        ex.alignments = 0
    if run.drive and run.sent and run.short_forward():
        return "单段前进已结束，已请求停车，请核对底盘反馈"
    if turn.result == "recheck_course":
        if (
            run.monitor.state == "search_detour"
            and not run.grid_deviation
            and not run.exit_conflict
        ):
            # The observation loop waits for confirmed standstill first.
            turn.loop.search_review = (j.index, c.feedback.track.generation)
            turn.loop.retries, turn.loop.recheck = 0, NEW_VIEW
            return Next.OBSERVE
        if (
            run.monitor.state in ("overshot", "deviating", "edge_lost")
            and not run.grid_deviation
            and not run.exit_conflict
        ):
            run.await_stop()
            turn.loop.recheck = "可能已经过原目标或失去其方位，先核对最近的观察方位和身份，不能切换到同类物体"
            return Next.OBSERVE
        reason = (
            "偏离栅格路径"
            if run.grid_deviation
            else "转向后平移进展不足"
            if run.rotated
            else "当前轨迹未能继续执行"
        )
        if run.exit_conflict:
            reason = "当前离站轨迹朝向近侧障碍"
        run.await_stop()
        if run.check_stalled_endpoint():
            turn.loop.recheck = (
                "已停车，先核对锁定地标是否就在身旁或部分出画，不能改去同类物。"
            )
            run.mark(turn.loop.recheck)
            return Next.OBSERVE
        sample = run.tools.take_snapshot() or run.frame()
        # Preserve whether the target was already visible for the outcome
        # evaluator. Never treat the earlier pixel as a new steering command.
        prior = {
            k: turn.obs.get(k) for k in ("target_visible", "target_consistent")
        } if run.exit_conflict and turn.obs else {}
        updated = run.recover_plan(prior, *sample, reason)
        if updated:
            turn.loop.retries, turn.loop.recheck = 0, updated
            return Next.OBSERVE
        if run.route_exhausted:
            return "当前路线无有效绕行，已停车并保留任务进度"
        if not ex.recover("轨迹冲突"):
            turn.loop.recheck = run.wait_for_scene(
                run.frame()[1], reason, visible=prior.get("target_visible")
            )
            if turn.loop.recheck:
                turn.loop.retries = 0
                return Next.OBSERVE
            return reason + "，任务未完成"
        turn.loop.recheck = (
            reason
            + "。先看是否已在地标附近，附近不必贴近或绕过，留有转身空间即可。未到达时根据新图选择不同的短程可见停点，避免重复同一指令。"
        )
        if ex.landmark.photo:
            turn.loop.recheck = "轨迹冲突，核对本段锁定目标是否已在身旁或已走过。不得更换地标，丢失时停车。"
        run.mark("停车自动复核 · " + turn.loop.recheck)
    else:
        if run.sent:
            ex.retries.pop("轨迹冲突", None)


def update_place(run, turn):
    with run.c.lock:
        return localize(run, turn) or commit_visit(run, turn)


# A stage either falls through, requests a new observation, or ends the loop.
# No downstream stage can execute a previous turn's decision after a retry.
STAGES = (
    begin_step,
    observe_step,
    handle_conflict,
    review_stop,
    resolve_block,
    assess_route,
    recover,
    update_place,
    change_approach,
    orient,
    dispatch,
    assess_motion,
)
