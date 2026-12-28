"""One observation transaction. Discard turn-local inputs after any refresh."""

import time
from dataclasses import dataclass
from typing import Callable

import arrival_policy
import observation_evidence as evidence
import observation_route as route
from exploration import bearing
from route_grid import GridGuide
from run_contracts import Refresh
from trail import Guide, Mark, Pose


@dataclass(slots=True)
class Observation:
    dest: int | None
    recheck: str | None
    detail: tuple | None
    different: Callable
    paired_pose: Callable
    grid_plan: GridGuide | None = None
    stamp: float | None = None
    jpeg: bytes | None = None
    pose: Pose | None = None
    generation: int | None = None
    graph: dict | None = None
    names: dict | None = None
    photos: list | None = None
    needs_location: bool | None = None
    anchor: int | None = None
    ranked: list | None = None
    best_views: dict | None = None
    elapsed: int | None = None
    guide: Guide | None = None
    selecting: bool | None = None
    alternative: list | None = None
    path: list | None = None
    ctx_rejoin: tuple | None = None
    lock: object | None = None
    choices: list | None = None
    images: list | None = None
    refs: list | None = None
    step: dict | None = None
    original_goal: str | None = None
    ctx: dict | None = None
    use_fusion: bool | None = None
    home_maps: list | None = None
    original_home: Mark | None = None
    place_candidates: list | None = None
    route_images: list | None = None
    survey: tuple | None = None
    archive: bool | None = None
    parked: bool | None = None
    source: str | None = None
    local: dict | None = None
    detections: dict | None = None
    obs: dict | None = None
    support: float | None = None
    mismatch: str | None = None
    conflict: str | None = None
    observation: tuple | None = None
    weak: bool | None = None


def observe(run, dest, recheck, detail, *, different, paired_pose):
    view = Observation(dest, recheck, detail, different, paired_pose)
    capture(run, view)
    match_places(run, view)
    # Map selection and scene context share a single consistent route revision.
    with run.c.lock:
        route.select_route(run, view)
        route.plan_return(run, view)
        route.bind_route(run, view)
        route.attach_references(run, view)
        route.compose_context(run, view)
        result = route.try_local_route(run, view)
    if result is None:
        result = route.verify_route(run, view)
    if result is not None:
        return None if result is Refresh.RETRY else result

    evidence.inspect_stop(run, view)
    if view.obs is None:
        if evidence.detect(run, view) is Refresh.RETRY:
            return None
        evidence.observe_scene(run, view)
    evidence.ground_candidate(run, view)
    evidence.associate(run, view)
    if (
        view.step["kind"] == "go"
        and view.obs["action"] == "arrived"
        and view.ctx.get("visual_leg")
    ):
        arrival_policy.judge_arrival(run, view)
    elif evidence.check_departure(run, view) is Refresh.RETRY:
        return None
    result = commit(run, view)
    return None if result is Refresh.RETRY else result


def capture(run, view):
    c = run.c
    run.register_route()
    report = run.handoff.report or {}
    ended = report.get("ended") if report.get("status") == "needs_observation" else None
    view.stamp, view.jpeg = run.frame_after(ended) if ended is not None else run.frame()
    with c.lock:
        run.check()
        leg = run.continuation
        if leg and leg.stationary is None and view.stamp > leg.frames[-1][0]:
            leg.stationary = (view.stamp, view.jpeg)
        view.graph = c.db.view(run.site)
        view.names = {n["id"]: n["name"] for n in view.graph["nodes"]}
        view.pose = view.paired_pose(c.feedback.track, view.stamp)
        view.generation = c.feedback.track.generation
        # Normal navigation already has a fixed semantic target. Don't
        # compare it to every previous viewpoint in the building.
        if (
            run.prefetch_path
            and view.pose
            and run.j.current["kind"] in ("go", "return", "revisit")
            and c.authorized
        ):
            key = run.preparation_key(run.j.index, view.generation)
            if run.prefetch.submit(
                key, view.stamp, view.pose, run.prefetch_path, refresh_after=6
            ):
                run.record(
                    "preparation_requested",
                    target_step=key[3],
                    revision=key[6],
                    stamp=view.stamp,
                    refresh=True,
                )
        view.needs_location = bool(
            run.picture_ids
            or view.dest
            or run.j.current["kind"] == "revisit"
            or run.search_phase == "B"
        )
        view.anchor = None
        view.photos = []
        if view.needs_location:
            nearby = [
                k
                for k in (
                    run.here,
                    view.dest,
                    *run.observed_path[:2],
                    *run.picture_ids,
                )
                if k in view.names
            ]
            candidates = nearby + c.db.spatial.candidates(run.site)
            view.anchor = c.db.spatial.locate(run.site, view.jpeg, candidates)
            if view.anchor:
                run.record("map_anchor", node=view.anchor, stamp=view.stamp)
                if (
                    view.anchor == view.dest
                    and run.trail.active
                    and run.trail.active.path[-1].node == view.dest
                    and view.pose
                    and view.pose.distance(run.trail.active.path[-1].pose) <= 0.6
                ):
                    view.photos = [
                        (k, c.db.photo(run.site, k))
                        for k in dict.fromkeys(candidates)
                        if k in view.names
                    ][:6]
            elif not run.here or view.recheck or not nearby:
                view.photos = c.db.gallery(run.site)
            else:
                view.photos = [
                    (k, c.db.photo(run.site, k)) for k in dict.fromkeys(nearby)
                ]


def match_places(run, view):
    c = run.c
    started = time.monotonic()
    query = None
    try:
        view.ranked, view.best_views = c.vision.match(view.jpeg, view.photos, query)
    except Exception:
        view.ranked, view.best_views = [], {}
        run.mark("本地检索不可用，沿用路线和视觉核验")
    view.elapsed = round((time.monotonic() - started) * 1000)


def commit(run, view):
    c = run.c
    # A broad scene match can still name the original start several
    # metres away. Never relabel that node as this first destination.
    if (
        view.ctx.get("visual_leg")
        and view.step["kind"] == "go"
        and not view.dest
        and run.j.index == 0
        and run.j.start
        and view.obs["action"] == "arrived"
        and view.obs["match"] == run.j.start
        and run.executive.departure
        and run.executive.left_previous(view.pose, view.generation)
        and run.executive.departure[0].distance(view.pose) > 0.8
    ):
        run.record("start_alias_rejected", node=run.j.start, stamp=view.stamp)
        view.obs = dict(view.obs, match=0)
    if view.obs["match"] and view.obs["match"] not in view.choices:
        view.obs = dict(
            view.obs, action="ambiguous", evidence="返回的地点编号不在参照中"
        )
    if view.different(view.jpeg, run.frame()[1]):
        run.mark("画面变化过大，丢弃旧决策")
        return Refresh.RETRY
    with c.lock:
        run.check()
        # Range and identity are independent. A distance dispute must not
        # banish an otherwise recognised candidate from the search history.
        visible = bool(
            view.obs.get("target_visible")
            and view.obs.get("target_consistent")
            and not view.mismatch
            and not view.conflict
            and not view.obs.get("appearance_dispute")
        )
        if (
            visible
            and view.obs.get("endpoint")
            and view.pose
            and view.obs.get("target_x")
            and view.obs.get("target_identity")
        ):
            view.observation = (
                (run.j.index, view.generation, run.j.current["goal"]),
                view.obs["target_identity"],
                bearing(view.pose, view.obs["target_x"]),
                None,
            )
        if view.observation and view.generation == c.feedback.track.generation:
            key, identity, ray, rejection = view.observation
            if identity and not visible:
                rejection = rejection or view.conflict or "候选未通过当前核验"
            run.candidates.note(
                key, view.stamp, identity, ray, rejection or view.conflict, view.pose
            )
            run.record(
                "candidate_evidence", stamp=view.stamp, **run.candidates.summary(key)
            )
        if view.step["kind"] == "go" and not view.ctx.get("visual_leg"):
            run.hint_pose = (
                view.pose if view.generation == c.feedback.track.generation else None
            )
            run.observation_pose = (
                (view.stamp, view.pose, view.generation) if run.hint_pose else None
            )
        if view.ctx.get("visual_leg"):
            if run.drive and (
                not view.pose or view.generation != c.feedback.track.generation
            ):
                raise RuntimeError("地标画面与里程未配对，保持停车")
            run.hint_pose = view.pose
            run.observation_pose = (view.stamp, view.pose, view.generation)
            if (
                view.step["kind"] == "go"
                and view.obs["action"] == "navigate"
                and view.ctx.get("left_previous") is False
                and run.here == run.j.previous_place
                and view.obs["match"]
                and view.obs["match"] != run.here
            ):
                # Rotating at a verified stop cannot relocate us to a new node.
                run.record(
                    "stationary_match",
                    stamp=view.stamp,
                    node=run.here,
                    candidate=view.obs["match"],
                )
                view.obs = dict(view.obs, match=run.here)
            run.survey_samples.clear()
            if view.survey:
                m, t, past = view.survey
                run.store_sightings(
                    view.obs.get("past_sightings", []),
                    view.ctx,
                    m.pose,
                    view.generation,
                    t,
                    past,
                    m.id,
                )
            if view.obs["action"] in ("navigate", "arrived") or (
                run.sent and run.stops
            ):
                run.store_sightings(
                    view.obs.get("sightings", []),
                    view.ctx,
                    view.pose,
                    view.generation,
                    view.stamp,
                    view.jpeg,
                )
            if view.obs.get("semantic"):
                run.record(
                    "local_dispatch",
                    action=view.obs["action"],
                    visible=view.obs["target_visible"],
                    instruction=view.obs["instruction"],
                )
                run.mark("本机规划 · " + view.obs["instruction"])
            elif view.obs["action"] == "navigate" and "aim_x" in view.obs:
                run.mark(
                    f"当前通路横坐标 {view.obs['aim_x']}/1000 · {'目标可见' if view.obs['target_visible'] else '目标不可见'}"
                )
        if (
            view.step["kind"] == "go"
            and view.pose
            and view.generation == c.feedback.track.generation
        ):
            if visible and view.obs.get("action") in ("navigate", "arrived"):
                run.executive.ambiguous_cues.discard(run.j.index)
                run.diagnostics.pop("instance_conflict", None)
            key = (run.j.index, view.generation, run.j.current["goal"])
            record_recovery_effect(
                run, key, view.pose, view.stamp, visible and not run.diagnostics.get("instance_conflict")
            )
            run.recovery_history.seen(key, view.pose)
        if view.mismatch or view.conflict:
            view.obs["identity_conflict"] = True
        run.note_observation(view.obs, view.mismatch or view.conflict)
        run.telemetry.scene = view.obs["scene"]
        if view.obs.get("action") in ("navigate", "arrived", "align", "person"):
            run.memory.append([view.obs["scene"], view.obs["instruction"]])
        run.mark(view.obs["evidence"])
    return view.obs, view.stamp, view.jpeg


def record_recovery_effect(run, key, pose, stamp, visible):
    """Finish the pending outcome once, including same-pose retries within a skill."""
    effect = run.recovery_history.after(key, pose, stamp, visible)
    if not effect:
        return
    if run.outcomes and effect["source"] == "replan":
        owner, row = run.outcomes[-1]
        if owner and owner == run.handoff.active and row["strategy"] == effect["strategy"]:
            row["effect"] = effect["effect"]
    run.record("recovery_evidence", goal=run.j.current["goal"], **effect)
