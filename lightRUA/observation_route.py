"""Bind map references and resolve route-only observations without a cloud call."""

import math
import time
from copy import deepcopy

import boundary
import instance
import intent
import route_alignment
import vocabulary
from fusion import window
from navigation import landmark_goal, landmark_reference
from planner import route_instruction
from route_grid import GridGuide, path_id
from run_contracts import NEW_VIEW, Refresh
from spatial import path_length, simplify_return, smooth_corridor
from trail import Guide, HomeGuide


def select_route(run, view):
    c = run.c
    run.check()
    view.ranked = run.executive.candidates(view.ranked, view.pose)
    run.executive.visit(view.pose, view.generation)
    if (
        view.pose
        and run.executive.mode == "Explore"
        and not run.executive.branches.returning
    ):
        run.executive.branches.advance(view.pose)
    run.telemetry.retrieval = (
        dict(node=view.ranked[0][0], score=view.ranked[0][1], ms=view.elapsed)
        if view.ranked
        else None
    )
    if run.search_phase == "B" and run.here == view.dest:
        # A remembered observer location is not proof that we are still there.
        run.here = None
    if run.j.current["kind"] == "revisit" and not view.dest:
        goal = run.j.current["goal"]
        candidates = [
            k
            for k, n in view.names.items()
            if n == goal or (len(goal) >= 2 and goal in n)
        ]
        if len({node for label, node in run.j.visits if label == goal}) > 1:
            raise RuntimeError("本次已有多个同名目标，未改绑历史实例")
        recent = c.db.store.recent(run.site, goal, exclude_run=run.trail.id)
        memory = c.db.store.lookup(run.site, goal)
        if intent.recent_target(goal):
            candidates = (
                [recent["approach"]]
                if recent and recent["approach"] in view.names
                else []
            )
            if candidates:
                run.bound_objects[
                    (run.j.index, view.generation, run.j.current["goal"])
                ] = recent["id"]
                run.record(
                    "visit_reference",
                    object_id=recent["id"],
                    source_run=recent["frame"],
                    node=candidates[0],
                )
        elif (
            memory
            and not memory["review_flag"]
            and memory["approach"] in view.names
            and (not candidates or set(candidates) <= set(memory["nodes"]))
        ):
            candidates = [memory["approach"]]
            run.bound_objects[(run.j.index, view.generation, run.j.current["goal"])] = (
                memory["id"]
            )
            run.record("visit_reference", object_id=memory["id"], node=candidates[0])
        if len(candidates) != 1:
            raise RuntimeError("没有唯一可用的重访记录，请指定场地和地点")
        view.dest = run.j.saved[goal] = candidates[0]
    view.selecting = run.trail.guide_index != run.j.index
    view.guide = run.trail.select(run.j)
    view.grid_plan = (
        run.grid_candidate(view.guide, view.pose, view.generation, view.dest)
        if view.selecting
        else None
    )
    if view.selecting and view.guide and run.j.current["kind"] == "revisit":
        history = None
        if (
            view.pose
            and view.pose.distance(view.guide.path[0].pose) <= 0.3
            and run.trail.generation == view.generation
        ):
            history = c.db.spatial.registered_return(
                run.site, run.trail.id, view.guide.path, run.route_text()
            )
        history = run.supported_alternative(history)
        if view.grid_plan and (
            not history or path_length(view.grid_plan.path) < path_length(history)
        ):
            view.guide = run.adopt_grid(view.grid_plan, path_length(view.guide.path))
        elif history:
            run.record(
                "registered_revisit",
                original_m=path_length(view.guide.path),
                planned_m=path_length(history),
                frames=[m.id for m in history],
            )
            run.trail.active = view.guide = Guide(history, forward=True)
            view.guide.refine_goal = False
        elif (
            view.guide.forward
            and view.pose
            and run.trail.generation == view.generation
            and view.pose.distance(view.guide.path[0].pose) <= 0.65
            and not c.db.spatial.closed(
                run.site, [view.guide.path[0].node, *view.guide.nodes()]
            )
        ):
            short = smooth_corridor(
                simplify_return(view.guide.path, run.route_text()),
                run.route_text(),
            )
            if len(short) < len(view.guide.path) and run.supported_alternative(short):
                run.record(
                    "revisit_smooth",
                    original_m=path_length(view.guide.path),
                    planned_m=path_length(short),
                    frames=[m.id for m in short],
                )
                run.trail.active = view.guide = Guide(short, forward=True)
                view.guide.refine_goal = False
    view.alternative = None


def plan_return(run, view):
    c = run.c
    if run.j.current["kind"] == "return" and run.here and view.dest:
        distance = path_length(view.guide.path) if view.guide else math.inf
        if not view.guide or (
            not run.sent
            and view.pose
            and not isinstance(view.guide, HomeGuide)
            and view.guide.path[0].node in (None, run.here)
            and view.pose.distance(view.guide.path[0].pose) <= 0.65
        ):
            closed = view.guide and c.db.spatial.closed(
                run.site, [run.here, *view.guide.nodes()]
            )
            if (
                view.selecting
                and view.guide
                and not closed
                and run.trail.generation == view.generation
            ):
                short = smooth_corridor(
                    simplify_return(view.guide.path, run.route_text()),
                    run.route_text(),
                )
                history = c.db.spatial.registered_return(
                    run.site, run.trail.id, short, run.route_text()
                )
                history = run.supported_alternative(history)
                if not run.supported_alternative(short):
                    short = view.guide.path
                home = run.home_candidate(
                    view.guide, view.pose, view.grid_plan, history
                )
                if home:
                    outbound_m = distance
                    run.trail.active = view.guide = home
                    distance = path_length(home.path)
                    run.record(
                        "home_goal",
                        node=view.dest,
                        frame=home.path[-1].id,
                        origin=vars(view.pose),
                        goal=vars(home.path[-1].pose),
                        outbound_m=outbound_m,
                        range_m=path_length(home.path),
                    )
                elif view.grid_plan and (
                    path_length(view.grid_plan.path) < path_length(history or short)
                    or (
                        not history
                        and run.grid
                        and not run.grid.supports_shortcut(short)
                    )
                ):
                    view.guide = run.adopt_grid(view.grid_plan, distance)
                    distance = path_length(view.guide.path)
                elif history or len(short) < len(view.guide.path):
                    old = distance
                    plan = history or short
                    run.trail.active = view.guide = Guide(plan, forward=bool(history))
                    distance = path_length(plan)
                    run.record(
                        "registered_return" if history else "return_loop_removed",
                        original_m=old,
                        planned_m=distance,
                        frames=[m.id for m in plan],
                    )
                    kind = "已配准历史通路" if history else "实走走廊简化"
                    run.mark(f"返程{kind} · {old:.1f} → {distance:.1f} 米")
            trace = []
            view.alternative = c.db.spatial.return_path(
                run.site,
                run.here,
                view.dest,
                run.route_text(),
                math.inf if closed else distance,
                run=run.trail.id,
                trace=trace,
            )
            if trace:
                run.record("route_prior", edges=trace, proposed=view.alternative)
            # An unregistered topological estimate has no geometry with
            # which to override a checked metric path.
            if (
                view.alternative
                and run.grid
                and run.grid.survey
                and isinstance(view.guide, GridGuide)
            ):
                view.alternative = None
            if closed and not view.alternative:
                raise RuntimeError("原返程通路已标记受阻，暂无符合要求的实走替代路线")
        if view.alternative:
            run.grid = None
            run.trail.active = view.guide = None
            if run.observed_path != view.alternative:
                run.record("map_return", start=run.here, path=view.alternative)
                run.mark(
                    "地图选路 · 实走通路 " + " → ".join(map(str, view.alternative))
                )
    run.telemetry.guidance = run.hint = None


def bind_route(run, view):
    c = run.c
    if view.guide:
        track = c.feedback.track
        run.trail.bind(track.generation)
        if not view.pose:
            raise RuntimeError("返程画面与里程无法配对")
        state = view.guide.alignment
        if state and state.pending is not None and view.stamp <= state.pending:
            # hint() advances the cursor. A pre-turn frame must not mutate it.
            view.path = view.guide.nodes()
            run.hint = dict(view.guide.target_hint(view.pose), can_align=False)
            return
        run.hint_pose = view.pose
        run.observation_pose = (view.stamp, view.pose, view.generation)
        candidate = view.guide.reconnect(view.pose)
        run.hint = view.guide.hint(view.pose)
        feedback = route_alignment.update(view.guide, run.hint, view.stamp)
        if feedback:
            run.record("route_alignment", stamp=view.stamp, **feedback)
        if candidate and candidate > view.guide.cursor:
            view.ctx_rejoin = (view.guide, candidate, view.pose, view.generation)
        else:
            view.ctx_rejoin = None
        run.hint["can_align"] = (
            abs(run.hint["turn_deg"])
            >= (18 if view.recheck == NEW_VIEW and run.route_attempts else 35)
            and not route_alignment.stalled(view.guide)
        )
        run.telemetry.guidance = deepcopy(run.hint)
        view.path = view.guide.nodes()
    else:
        view.path = view.alternative or (
            c.db.path(run.site, run.here, view.dest) if run.here and view.dest else []
        )
    run.disconnected_route = bool(
        view.dest and run.here and run.here != view.dest and not view.path
    )
    if run.disconnected_route:
        view.recheck = "当前地点没有已知可用连接，仅重新定位有其他可用路线的已知地点。"
    run.observed_path = view.path


def attach_references(run, view):
    c = run.c
    view.lock = run.executive.landmark
    focused = (
        run.j.current["kind"] == "go"
        and (
            view.lock.photo is not None
            or len(run.j.steps) > 1
            or landmark_reference(run.j.current["goal"]) is not None
        )
        and not view.dest
        and not view.guide
    )
    # Keep the explicit references and the best local matches. Recently
    # saved views of unrelated places are not part of the active goal.
    count = (
        (1 if view.lock.photo else 2)
        if focused
        else (3 if view.recheck or not run.here else 1)
    )
    recent_count = (
        5 if view.recheck or (view.dest and not run.here) else 1 if run.here else 2
    )
    view.choices = []
    for key in [
        *view.path[:2],
        view.dest,
        view.anchor,
        run.here,
        *run.picture_ids,
        *(k for k, score in view.ranked[:count]),
        *list(reversed(view.names))[
            : 0 if focused or not view.needs_location or view.anchor else recent_count
        ],
    ]:
        if key in view.names and key not in view.choices and len(view.choices) < 5:
            view.choices.append(key)
    view.refs = [dict(id=k, scene=view.names[k]) for k in view.choices]
    if (run.j.current["kind"] == "return" and view.dest
            and view.dest == run.j.start and not run.executive.branches.returning):
        for ref in view.refs:
            ref["role"] = "出发位置" if ref["id"] == view.dest else "对照地点"
    view.images = [view.jpeg] + [
        view.best_views.get(k) or c.db.photo(run.site, k) for k in view.choices
    ]
    if view.guide and run.hint["frame"] > 0:
        view.images.append(c.db.keyframe(run.site, run.hint["frame"]))
        view.refs.append(dict(route_frame=run.hint["frame"]))
    elif not view.guide and run.here and view.path:
        sequence = c.db.edge_sequence(run.site, run.here, view.path[0])
        if sequence:
            # Use the measured direction only. Never invert a forward RGB view.
            for i in sorted({1, len(sequence) // 2}):
                approach = c.db.keyframe(run.site, sequence[i])
                if approach:
                    view.images.append(approach)
                    view.refs.append(dict(passage=[run.here, view.path[0]], offset=i))
    ref_id = view.dest or next(
        (k for k in run.picture_ids if f"{k}" in run.j.current["goal"]), None
    )
    run.review_ref = c.db.photo(run.site, ref_id) if ref_id in view.names else None
    if run.person and run.search_phase != "B":
        view.images.append(run.person["image"])
        view.refs.append(dict(person=run.person["goal"]))
    view.step = (
        run.j.current
        if run.search_phase != "B"
        else dict(kind="return", goal="返回最后目击点")
    )
    if run.executive.branches.returning:
        view.step = dict(
            kind="return", goal=f"回到之前的岔路口地点 {view.dest}，在路口停下"
        )
    view.survey = None
    view.original_goal = view.step["goal"]


def compose_context(run, view):
    c = run.c
    if view.step["kind"] == "go":
        view.step = dict(view.step, goal=landmark_goal(view.original_goal))
        view.step.pop("native_instruction", None)
        view.step.pop("dispatched", None)
    view.ctx = dict(
        current=view.step,
        session=dict(
            step=run.j.index,
            home=run.j.start,
            last_verified=run.j.previous_place,
            visited=run.j.visits[-6:],
            bound_destination=view.dest,
            capabilities=[
                "inspect",
                "navigate",
                "map_route",
                "turn",
                "search",
                "follow",
            ],
        ),
        goal_observation=view.step["kind"] in ("go", "return", "revisit"),
        execution=run.executive.context(),
        localization=view.ranked[:3],
        short_forward_and_stop=run.short_forward(),
        destination=view.dest,
        waypoints=view.path[:2],
        references=view.refs,
        recent=list(run.memory),
        stops=run.stops,
    )
    if view.original_goal != view.step["goal"]:
        view.ctx["departure_context"] = view.original_goal.strip().removesuffix(
            view.step["goal"]
        )
    if (
        view.step["kind"] == "go"
        and (
            len(run.j.steps) > 1
            or intent.endpoint_kind(view.step["goal"]) == "threshold"
            or (
                run.drive
                and view.pose is not None
                and not run.picture_ids
                and intent.vicinity_goal(view.step["goal"])
                and vocabulary.query_label(view.step["goal"]) is not None
            )
            or landmark_reference(view.step["goal"]) is not None
            or run.j.previous_place is not None
            or run.executive.mode == "Explore"
            or run.executive.seen_goal
            or run.parked_goal()
        )
        and not view.guide
    ):
        view.ctx["visual_leg"] = True
        view.ctx["lock_landmark"] = True
        if (
            run.drive
            and not run.j.confirmed
            and not run.picture_ids
            and instance.available()
        ):
            view.ctx["track_instance"] = True
        if view.pose and run.executive.departure is None:
            run.executive.departure = (view.pose, view.generation)
        if run.j.previous_place is not None:
            angle = run.executive.exit_bearing(view.pose, view.generation)
            if angle is not None:
                view.ctx["exit_landmark"] = dict(
                    identity=run.executive.exit_landmark.identity,
                    bearing_deg=round(math.degrees(angle)),
                )
            view.ctx["previous_place"] = run.j.previous_place
            view.ctx["left_previous"] = run.executive.left_previous(
                view.pose, view.generation
            )
        view.ctx["upcoming"] = [
            dict(step=i, goal=landmark_goal(s["goal"]))
            for i, s in enumerate(run.j.steps)
            if i > run.j.index and s["kind"] == "go"
        ]
        if (
            view.ctx["upcoming"]
            and run.survey_samples
            and run.trail.generation == view.generation
            and view.pose
        ):
            # Read just one already archived mid-leg view at rest, once.
            samples = [
                (m, t)
                for index, m, t in run.survey_samples
                if index == run.j.index and m.pose.distance(view.pose) > 0.75
            ]
            if samples:
                m, t = samples[len(samples) // 2]
                past = c.db.keyframe(run.site, m.id)
                if past:
                    view.survey = (m, t, past)
                    view.refs.append(dict(sample_frame=m.id))
                    view.images.append(past)
                    view.ctx["sample_frame"] = m.id
        spatial = run.map_hint(view.pose, view.generation)
        if spatial:
            run.record("spatial_hint", stamp=view.stamp, **spatial)
            if "bearing_deg" in spatial:
                view.ctx["map_hint"] = dict(
                    bearing_deg=spatial["bearing_deg"],
                    observations=spatial["observations"],
                )
        cue = (
            None
            if view.lock.photo or (spatial and "xy" in spatial)
            else run.executive.recall(view.pose, view.generation)
        )
        if cue:
            view.ctx["prior_sighting"], photo = cue
            view.refs.append(dict(sighting=run.j.index))
            view.images.append(photo)
            run.mark(f"调用第 {run.j.index + 1} 段地标先前目击画面")
        if view.lock.photo:
            if view.lock.last_ray and view.pose:
                old, ray, epoch = view.lock.last_ray
                delta = math.degrees(math.remainder(ray - view.pose.yaw, math.tau))
                if (
                    epoch == view.generation
                    and old.distance(view.pose) <= 0.65
                    and abs(delta) <= 50
                ):
                    view.ctx["detail_x"] = round(500 - 10 * delta)
            view.ctx["locked_identity"] = view.lock.identity
            view.refs.append(dict(locked_step=run.j.index))
            view.images.append(view.lock.photo)
    if (
        not view.guide
        and view.path
        and view.step["kind"] == "revisit"
        and run.search_phase != "B"
    ):
        view.ctx["visual_leg"] = view.ctx["graph_leg"] = True
    if view.recheck:
        view.ctx["relocalize"] = view.recheck
    if run.hint:
        view.ctx["route"] = run.hint
    elif view.path:
        view.ctx["unverified_reverse"] = any(
            [a, b] not in view.graph["links"]
            for a, b in zip([run.here] + view.path, view.path)
        )
    if run.j.index and run.j.steps[run.j.index - 1]["kind"] == "turn":
        view.ctx["completed_turn"] = run.j.steps[run.j.index - 1]["goal"]


def try_local_route(run, view):
    c = run.c
    if view.guide and view.guide.alignment and view.guide.alignment.pending is not None:
        return Refresh.RETRY
    # A resumed mission can plan before the operator authorizes movement.
    # Endpoint verification and execution retain their separate gates.
    measured_route = (
        view.guide
        and run.drive
        and view.dest
        and len(view.guide.path) > 1
    )
    view.use_fusion = measured_route and c.authorized
    # Before the terminal area local_goal can only select the measured
    # heading or waypoint. No cloud scene match can advance this step.
    local_route = (
        measured_route
        and not view.ctx_rejoin
        and (
            not view.recheck
            or (view.guide and view.recheck == NEW_VIEW and run.route_attempts > 0)
        )
        and not run.stops
        and not run.j.confirmed
        and run.here in view.names
        and run.here != view.dest
        and run.j.current["kind"] in ("return", "revisit")
        and not run.executive.branches.returning
        and not run.search_phase
        and view.guide.path[-1].node == view.dest
        and not run.hint["near"]
        and not (
            run.j.current["kind"] == "revisit"
            and run.j.descriptions.get(view.dest)
            and run.hint["frames_left"] == 0
            and run.hint["goal_distance_m"] <= 2.6
            and not run.hint["can_align"]
        )
        and (isinstance(view.guide, HomeGuide) or run.hint["goal_distance_m"] > 1.6)
        and view.guide.on_current_edge(view.pose)
        and not c.db.spatial.closed(run.site, [run.here, *view.path])
    )
    terminal = boundary.route_endpoint(view.ctx, view.anchor, view.ranked)
    if (
        terminal
        and view.use_fusion
        and not view.ctx_rejoin
        and not run.search_phase
        and view.guide.path[-1].node == view.dest
        and not run.executive.branches.returning
        and c.vision.session is not None
        and c.feedback.track.view(time.monotonic())["still"]
    ):
        run.record("local_endpoint", stamp=view.stamp, node=view.dest)
        run.telemetry.cloud["local_checks"] += 1
        run.mark(terminal["evidence"])
        return terminal, view.stamp, view.jpeg
    if local_route:
        if route_alignment.needs_recovery(view.guide, run.hint):
            return (
                dict(
                    action="relocalize",
                    route_alignment="stalled",
                    match=0,
                    scene=run.telemetry.scene,
                    evidence=route_alignment.STALLED,
                    instruction="Stop.",
                ),
                view.stamp,
                view.jpeg,
            )
        action = "align" if run.hint["can_align"] else "navigate"
        run.record(
            "route_dispatch",
            path_id=path_id(view.guide),
            action=action,
            guide=run.hint.copy(),
            stamp=view.stamp,
            grid=isinstance(view.guide, GridGuide),
        )
        origin = (
            "LightNav 自主返程"
            if isinstance(view.guide, HomeGuide)
            else "通行栅格 A*"
            if isinstance(view.guide, GridGuide)
            else "本机沿实走路线定位"
        )
        note = f"{origin} · 距终点约 {run.hint['goal_distance_m']:.2f} m"
        run.mark(note)
        return (
            dict(
                action=action,
                match=0,
                scene=run.telemetry.scene,
                evidence=note,
                instruction=route_instruction(run.hint),
            ),
            view.stamp,
            view.jpeg,
        )
    view.home_maps = []
    if (
        view.use_fusion
        and not view.ctx_rejoin
        and not run.search_phase
        and not run.executive.branches.returning
        and view.step["kind"] == "return"
        and not view.recheck
        and run.hint["near"]
        and run.hint["goal_distance_m"] <= 0.50
        and view.dest == run.j.start
        and view.anchor in (None, view.dest)
        and run.trail.points
        and run.trail.points[0].node == view.dest
        and view.guide.path[-1].id == run.trail.points[0].id
        and run.sfm_cache
        and c.feedback.track.view(time.monotonic())["still"]
    ):
        view.home_maps = c.db.spatial.models(run.site, run.trail.id)
        view.original_home = run.trail.points[0]
    if isinstance(view.guide, (GridGuide, HomeGuide)):
        # Virtual segments are not a recorded image sequence for LoTIS.
        view.use_fusion = False
    if view.use_fusion:
        view.route_images = [
            (mark.id, c.db.keyframe(run.site, mark.id)) for mark in window(view.guide)
        ]
        view.place_candidates = view.ranked if c.vision.session is not None else []


def verify_route(run, view):
    c = run.c
    if view.guide and view.ctx_rejoin:
        run.reconnect_route(*view.ctx_rejoin, view.stamp, view.jpeg)
        return Refresh.RETRY
    if view.home_maps:
        from relocalize import verify_home

        try:
            votes = verify_home(
                view.original_home, view.pose, view.home_maps, run.sfm_cache, view.jpeg
            )
        except Exception as exc:
            run.record("home_pnp_unavailable", error=type(exc).__name__)
            votes = 0
        if votes >= 2:
            if view.different(view.jpeg, run.frame()[1]):
                return Refresh.RETRY
            with c.lock:
                run.check()
                run.trail.bind(c.feedback.track.generation)
                if (
                    not c.authorized
                    or not c.feedback.track.view(time.monotonic())["still"]
                ):
                    return Refresh.RETRY
                note = f"起点相对位姿与 {votes} 份三维地图一致"
                run.telemetry.cloud["local_checks"] += 1
                run.record("home_pnp", stamp=view.stamp, node=view.dest, maps=votes)
                run.mark(note)
                return (
                    dict(
                        action="arrived",
                        match=view.dest,
                        scene=view.names[view.dest],
                        evidence=note,
                        instruction="Stop.",
                        local=True,
                    ),
                    view.stamp,
                    view.jpeg,
                )
    if view.use_fusion:
        run.mark("停车核对返程路标 · LoTIS")
        result = run.route_vision.observe(
            view.guide,
            view.pose,
            run.hint,
            view.place_candidates,
            view.route_images,
            view.jpeg,
        )
        with c.lock:
            run.check()
            run.trail.bind(c.feedback.track.generation)
            run.hint["fusion"] = result
            run.telemetry.guidance = deepcopy(run.hint)
            run.record("fusion", result=result, stamp=view.stamp)
            run.mark("LoTIS · " + result["status"])
        if view.different(view.jpeg, run.frame()[1]):
            run.mark("停车画面变化，重新核对路标")
            return Refresh.RETRY
