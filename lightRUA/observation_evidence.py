"""Acquire candidate evidence and resolve identity before evaluating an arrival."""

import math
import time

import boundary
import harness
import intent
import vocabulary
from exploration import bearing
from navigation import corridor_check, disputed_side
from run_contracts import Refresh


def inspect_stop(run, view):
    c = run.c
    view.archive = (
        view.step["kind"] not in ("follow", "recall") and run.search_phase != "B"
    )
    if view.archive:
        pic = run.sample_image(
            view.stamp, view.jpeg, "vlnce", review=("observe", view.ctx)
        )
        run.observation_rgb = (view.stamp, pic) if pic else None
    pending, run.endpoint_pending = run.endpoint_pending, None
    view.parked = run.parked_goal()
    if view.detail:
        previous, origin, epoch, _ = view.detail
        if not (
            view.parked
            and view.pose
            and view.generation == epoch
            and view.stamp > previous
            and view.pose.distance(origin) <= 0.10
            and abs(math.remainder(view.pose.yaw - origin.yaw, math.tau)) < 0.09
        ):
            raise RuntimeError("近景重定位需要同一停车位置的新画面")
    view.source = None
    if (
        view.parked
        and run.park_box
        and run.box_flow
        and run.park_check[1] == view.generation
        and not run.park_projection
    ):
        with c.camera.lock:
            frames = list(c.camera.frames)
        if run.box_flow.bridge(frames, view.stamp):
            run.record("brake_track", stamp=view.stamp, paired_until=run.box_flow.stamp)
    if view.parked and not (
        run.drive
        and c.authorized
        and view.pose
        and run.park_check[1] == view.generation
        and c.feedback.track.view(time.monotonic())["still"]
        and view.lock.identity
        and not view.guide
        and view.step["kind"] == "go"
        and not view.dest
    ):
        raise RuntimeError("近处核验缺少稳定的原目标或静止反馈，保持停车")
    if (view.parked and not run.j.confirmed) or (
        pending
        and run.j.confirmed
        and pending.step == run.j.index
        and run.j.confirmed[1] == pending.first_stamp
        and view.pose
        and view.generation == pending.generation
        and view.pose.distance(pending.pose) <= 0.1
        and abs(math.remainder(view.pose.yaw - pending.pose.yaw, math.tau)) < 0.09
        and view.stamp > pending.after
        and not view.different(view.jpeg, run.reference)
        and c.authorized
        and c.feedback.track.view(time.monotonic())["still"]
    ):
        if pending and pending.entry and not view.parked:
            # Independent exposure, same stopped pose and stable scene checked above.
            view.obs = dict(pending.entry, endpoint=True, entry_continuity=True)
            view.source = "threshold"
            run.record("entry_continuity", stamp=view.stamp, first=pending.first_stamp)
        else:
            view.obs, view.source = run.read_endpoint(
                view.step["goal"],
                view.lock.identity,
                view.pose,
                view.stamp,
                view.jpeg,
                pending,
                view.detail,
            )
        return


def detect(run, view):
    c = run.c
    if view.parked:
        raise RuntimeError("近处核验缺少同一停车点的新画面，保持停车")
    view.detections = {}
    fusion = (run.hint or {}).get("fusion") or {}
    located = bool(
        view.use_fusion
        and view.step["kind"] == "revisit"
        and not run.j.confirmed
        and not view.recheck
        and not run.stops
        and not run.search_phase
        and not run.executive.branches.returning
        and run.hint["frames_left"] == 0
        and not run.hint["near"]
        and not run.hint["can_align"]
        and run.hint["next_place"] == view.dest
        and 0.8 <= run.hint["goal_distance_m"] <= 2.6
        and view.anchor in (None, view.dest)
        and view.guide.on_current_edge(view.pose)
        and fusion.get("status") == "方向一致"
        and fusion.get("place") == view.dest
        and fusion.get("frame") == view.guide.path[-1].id
        and fusion.get("visibility", 0) >= 0.90
        and fusion.get("similarity", 0) >= 0.60
    )
    if c.use_world and (
        located or (view.step["kind"] == "go" and not view.guide and not view.dest)
    ):
        start_world = time.monotonic()
        try:
            view.detections = vocabulary.observe(view.jpeg, view.ctx)
        except Exception as exc:
            c.use_world = False
            run.record("world_unavailable", error=type(exc).__name__)
        run.record(
            "world_observation",
            stamp=view.stamp,
            hits=dict(view.detections),
            detector_reason=getattr(view.detections, "reason", None),
            candidates=len(getattr(view.detections, "candidates", ())),
            query=vocabulary.query_label(view.step["goal"]),
            detection_state=(
                "unavailable"
                if not c.use_world
                else "matched"
                if -1 in view.detections
                else "no_match"
                if vocabulary.query_label(view.step["goal"])
                else "no_query"
            ),
            ms=round(1000 * (time.monotonic() - start_world)),
        )
        run.check()
    view.local = (
        boundary.bound_revisit(
            view.ctx,
            view.detections.get(-1),
            run.j.descriptions.get(view.dest),
            located,
        )
        if located
        else None
    )
    if view.local:
        if view.different(view.jpeg, run.frame()[1]):
            return Refresh.RETRY
        with c.lock:
            run.check()
            run.trail.bind(c.feedback.track.generation)
            if not c.authorized or not c.feedback.track.view(time.monotonic())["still"]:
                return Refresh.RETRY
            run.telemetry.cloud["local_checks"] += 1
            run.record(
                "local_revisit", stamp=view.stamp, node=view.dest, frame=fusion["frame"]
            )
    if (
        view.step["kind"] == "go"
        and view.detections.get(-1)
        and not run.picture_ids
        and view.ctx.get("visual_leg")
        and view.pose
    ):
        with c.lock:
            run.check()
            known = c.db.store.hint(
                run.site, run.trail.id, view.step["goal"], view.pose
            )
            if (
                known
                and known["inliers"] >= 2
                and "bearing_deg" in known
                and view.generation == c.feedback.track.generation
                and abs(
                    known["bearing_deg"]
                    - view.ctx.get("map_hint", {}).get("bearing_deg", 999)
                )
                < 10
            ):
                view.local = boundary.known_observation(
                    view.ctx, view.detections[-1], known["object_id"]
                )
                if view.local:
                    run.telemetry.cloud["local_checks"] += 1
                    run.record(
                        "known_instance",
                        stamp=view.stamp,
                        instance=known["object_id"],
                    )
    if (
        not view.local
        and not run.sent
        and not run.stops
        and not run.j.confirmed
        and not run.j.start
        and not view.recheck
        and not run.picture_ids
        and not run.search_phase
        and run.executive.mode == "Navigate"
        and not run.executive.landmark.photo
    ):
        view.local = boundary.visible_start(view.ctx, view.detections.get(-1))
        if view.local:
            if view.different(view.jpeg, run.frame()[1]):
                return Refresh.RETRY
            view.ctx["visual_leg"] = view.ctx["lock_landmark"] = True
            with c.lock:
                run.check()
                run.telemetry.cloud["local_checks"] += 1
                run.record(
                    "local_visible",
                    stamp=view.stamp,
                    label=view.detections[-1]["label"],
                )


def observe_scene(run, view):
    c = run.c
    if run.visual_hint and view.pose and not run.j.confirmed and not view.dest:
        i, epoch, ts, origin, hint = run.visual_hint
        if (
            i == run.j.index
            and epoch == view.generation
            and 0 <= view.stamp - ts < 2
            and view.pose.distance(origin) < 0.35
            and abs(math.remainder(view.pose.yaw - origin.yaw, math.tau)) < 0.25
        ):
            view.ctx["模型连续指向（仅供定位，不能证明目标身份或到达）"] = dict(
                left_deg=round(
                    math.degrees(math.remainder(hint["yaw"] - view.pose.yaw, math.tau))
                ),
                dy=hint["dy"],
            )
    if (
        not view.local
        and view.step["kind"] == "go"
        and (
            run.j.index in run.executive.ambiguous_cues
            or (
                run.diagnostics.get("step") == run.j.index
                and (
                    run.diagnostics.get("instance_conflict")
                    or run.diagnostics.get("candidates", 0) > 1
                )
            )
        )
    ):
        view.ctx["候选消歧"] = (
            "先前出现多个候选或实例证据冲突，请结合当前限定和相邻参照物区分目标。"
        )
    if (
        not view.local
        and run.drive
        and c.authorized
        and run.sent
        and not run.j.confirmed
        and not view.guide
        and not view.dest
        and view.step["kind"] == "go"
        and intent.endpoint_kind(view.step["goal"]) == "threshold"
    ):
        history = intent.entry_history(
            run.approach_frames, run.j.index, view.generation, view.stamp, view.pose
        )
        if history:
            view.ctx["entry_history"] = []
            for t, p, pic in history:
                meta = dict(
                    entry_history=len(view.ctx["entry_history"]) + 1,
                    age_s=round(view.stamp - t, 2),
                    motion_m=round(p.distance(view.pose), 2),
                    yaw_deg=round(
                        math.degrees(math.remainder(view.pose.yaw - p.yaw, math.tau))
                    ),
                )
                view.ctx["entry_history"].append(meta)
                view.refs.append(meta)
                view.images.append(pic)
            run.record(
                "entry_history", stamp=view.stamp, views=view.ctx["entry_history"]
            )
    if not view.local and run.bind_step() and view.step["kind"] == "go":
        if run.reflection:
            view.ctx["同场地历史观察经验（只用于辨认，不沿用历史方向）"] = {
                k: v for k, v in run.reflection.items() if k != "runs"
            }
        advice = run.handoff.recovery_context(run.handoff.active, run.outcomes)
        if advice and not run.j.confirmed and not view.guide and not view.dest:
            view.ctx["recovery_context"] = advice
    if not view.local and view.step["kind"] == "go" and run.handoff.report:
        report = run.handoff.report
        view.ctx["上一技能结果（仅历史线索，需按当前画面确认）"] = {
            k: report[k]
            for k in ("goal", "state", "stop", "verify", "attempts", "status")
        }
        view.ctx["上一技能结果（仅历史线索，需按当前画面确认）"]["反证"] = [
            row["rejected"] for row in report["candidates"]["rejected"]
        ]
    if (
        not view.local
        and run.drive
        and not view.recheck
        and not run.j.confirmed
        and run.bind_step()
    ):
        cache_key = run.handoff.active, harness.revision(c.db.db, run.site)
        view.obs = run.observation_cache.observe(
            cache_key,
            view.stamp,
            view.ctx,
            view.images,
            lambda: run.ask("observe", view.ctx, view.images),
        )
        run.check()
        if run.observation_cache.hit:
            run.record("observation_reused", stamp=view.stamp)
    else:
        view.obs = view.local or run.ask("observe", view.ctx, view.images)
    view.obs = vocabulary.bind_detected(view.obs, view.detections)
    if view.obs.get("local_box"):
        run.record(
            "detector_bound",
            stamp=view.stamp,
            after_disambiguation=-1 not in view.detections,
        )
    if view.detections and view.ctx.get("upcoming"):
        sights = list(view.obs.get("sightings", []))
        for i, hit in view.detections.items():
            if i >= 0 and not any(row["step"] == i for row in sights):
                sights.append(dict(step=i, image_x=hit["x"]))
        view.obs = dict(view.obs, sightings=sights)


def ground_candidate(run, view):
    c = run.c
    view.support = None
    view.mismatch = view.conflict = view.observation = None
    if (
        view.step["kind"] == "go"
        and not view.dest
        and not view.guide
        and not view.obs.get("endpoint")
    ):
        view.mismatch = view.lock.reference_issue(
            view.step["goal"],
            view.obs,
            prior_sighting=bool(
                view.ctx.get("prior_sighting") and not view.obs.get("local")
            ),
        )
        probing = (
            run.entry_probe
            and run.entry_probe[:2] == (run.j.index, view.generation)
            and view.pose
            and run.entry_probe[2]
            and run.entry_probe[2].distance(view.pose) <= 0.25
        )
        entry = intent.entry_decision(
            view.step["goal"],
            view.obs,
            run.drive
            and c.authorized
            and ((run.sent and run.stops) or probing)
            and view.pose
            and not view.mismatch
            and view.ctx.get("visual_leg")
            and view.obs["action"] in ("navigate", "arrived")
            and c.feedback.track.view(time.monotonic())["still"],
            history=bool(view.ctx.get("entry_history")),
            probe=bool(probing),
        )
        if (
            not entry
            and not view.mismatch
            and run.drive
            and c.authorized
            and view.pose
            and not view.guide
            and not view.dest
            and not run.trail.active
            and view.obs.get("action") in ("navigate", "ambiguous", "arrived")
            and intent.inspect_opening(view.step["goal"], view.obs)
            and c.feedback.track.view(time.monotonic())["still"]
        ):
            entry = "inspect"
        if (
            probing
            and not entry
            and view.obs.get("room_evidence") != "contradicted"
            and (
                intent.opening(view.obs.get("scene", ""))
                or view.obs.get("room_evidence") == "compatible"
            )
            and not view.obs.get("target_visible")
        ):
            entry = "inspect"
        if (
            not entry
            and run.drive
            and c.authorized
            and view.pose
            and not view.mismatch
            and intent.endpoint_kind(view.step["goal"]) == "threshold"
            and view.obs.get("entry_side") == "inside"
            and view.obs.get("room_evidence") == "compatible"
            and c.feedback.track.view(time.monotonic())["still"]
        ):
            entry = "inspect"
        if run.entry_probe and not entry:
            run.entry_probe = None
        if entry:
            run.record(
                "entry_boundary",
                stamp=view.stamp,
                decision=entry,
                pose=vars(view.pose),
                semantic_match=view.obs.get("target_consistent"),
            )
            if entry == "threshold":
                view.obs = dict(
                    view.obs,
                    action="arrived",
                    instruction="Stop.",
                    proximity="near",
                    entry_boundary=True,
                    entry_from_history=bool(
                        view.ctx.get("entry_history")
                        and view.obs.get("entry_transition") == "at_threshold"
                    ),
                    target_visible=True,
                    target_consistent=True,
                    aim_x=view.obs["target_x"],
                )
            else:
                view.obs = dict(
                    view.obs,
                    action="ambiguous",
                    instruction="Stop.",
                    evidence="房间与入口位置需分开判断，先调整视角定位门槛",
                    entry_uncertain=True,
                    target_visible=False,
                    target_consistent=False,
                    target_box=[],
                )
        if (
            hasattr(run, "candidates")
            and view.obs.get("semantic")
            and not view.obs.get("entry_from_history")
        ):
            key = (run.j.index, view.generation, run.j.current["goal"])
            identity = (
                view.obs.get("target_identity")
                if view.obs.get("target_visible")
                else None
            )
            ray = (
                bearing(view.pose, view.obs["target_x"])
                if view.pose and identity and view.obs.get("target_x") is not None
                else None
            )
            rejection = view.mismatch or (
                "目标身份不一致"
                if identity and not view.obs.get("target_consistent")
                else None
            )
            view.observation = key, identity, ray, rejection
        if view.mismatch:
            run.record(
                "reference_rejected",
                stamp=view.stamp,
                reason=view.mismatch,
                candidate=view.obs.get("target_identity"),
            )
            view.obs = dict(
                view.obs,
                action="ambiguous",
                target_visible=False,
                target_consistent=False,
                match=0,
                instruction="Stop.",
                evidence=view.mismatch,
                scan_x=view.obs.get("target_x")
                if view.obs.get("anchor_state") == "ambiguous"
                and view.obs.get("target_consistent")
                else None,
                proximity="uncertain",
                target_x=500,
                aim_x=500,
                base_y=0,
                target_box=[],
            )


def associate(run, view):
    c = run.c
    if view.ctx.get("lock_landmark") and not view.mismatch:
        view.lock.note_terrain(view.obs)
        if (
            view.lock.last_view
            and view.obs.get("target_visible")
            and view.obs["action"] in ("navigate", "arrived")
        ):
            try:
                view.support = c.vision.landmark_support(
                    view.lock.last_view, view.jpeg, view.obs.get("target_x")
                )
            except Exception as exc:
                run.record("local_view_unavailable", error=type(exc).__name__)
                run.mark("本机地标特征不可用，保留云端复核")
            run.check()
            if view.support is not None:
                run.record(
                    "landmark_support", score=round(view.support, 3), stamp=view.stamp
                )
        if (
            not view.dest
            and not view.guide
            and run.foreground_stop(view.obs, view.pose, view.generation, view.recheck)
        ):
            view.obs = dict(
                view.obs, action="arrived", foreground=True, instruction="Stop."
            )
        # A distant departure crop is unreliable after a large viewpoint change.
        # It still vetoes movement. Allow independent, live-only arrival verification.
        view.weak = (
            view.obs["action"] == "arrived"
            and view.obs.get("target_visible")
            and view.obs.get("target_consistent") is True
            and view.support is not None
            and view.support < 0.60
            and view.lock.last_ray
            and view.pose
            and view.lock.last_ray[2] == view.generation
            and view.lock.last_ray[0].distance(view.pose) >= 0.6
            and run.sent
            and run.drive
        )
        candidate = (
            None
            if view.parked
            else run.endpoint_candidate(
                view.obs, view.pose, view.generation, view.stamp, view.jpeg, view.weak
            )
        )
        if candidate:
            view.obs = candidate
        if (
            not view.dest
            and not run.trail.active
            and intent.endpoint_kind(view.step["goal"]) != "threshold"
        ):
            view.obs = view.lock.search(view.obs)
        view.conflict = view.lock.conflict(
            view.obs,
            view.pose,
            view.generation,
            None if view.weak or candidate or view.parked else view.support,
        )
        if (
            not run.j.confirmed
            and not view.parked
            and not view.guide
            and not view.dest
            and view.obs["action"] == "navigate"
            and view.obs.get("target_visible")
            and view.lock.repeat_mismatch(
                view.pose, view.generation, view.obs.get("target_x"), view.support
            )
        ):
            view.conflict = "同一视角连续出现实例匹配冲突"
            view.obs = dict(view.obs, appearance_dispute=True)
        if view.conflict:
            with c.lock:
                run.check()
                run.record(
                    "landmark_conflict",
                    reason=view.conflict,
                    identity=view.lock.identity,
                    candidate=view.obs.get("target_identity"),
                    stamp=view.stamp,
                )
            view.obs = dict(
                view.obs,
                action="ambiguous",
                instruction="Stop.",
                evidence=view.conflict,
            )


def check_departure(run, view):
    c = run.c
    if (
        not view.obs.get("semantic")
        and (
            view.ctx.get("prior_sighting")
            or view.obs.get("near_ramp")
            or view.obs.get("ramp_path") in ("ramp_on_left", "ramp_on_right")
            or (
                view.ctx.get("lock_landmark") and run.j.index in run.executive.sightings
            )
        )
        and view.obs["action"] == "navigate"
        and view.obs.get("target_visible")
        # The local visual check already rejects an unclear or blocked
        # corridor. A second answer could never make that decision valid.
        and view.obs.get("clear_leg", True)
        and view.obs.get("ramp_path") not in ("blocked", "unknown")
    ):
        current_stamp, current_image = run.frame()
        if current_stamp <= view.stamp or view.different(view.jpeg, current_image):
            run.mark("需新鲜且稳定的实况核验先前地标")
            return Refresh.RETRY
        # Cloud rechecks see only the fresh view. Neither verification
        # path can originate an action or declare arrival.
        check_ctx = dict(current=view.step)
        if (
            view.ctx.get("lock_landmark")
            and "target_x" in view.obs
            and view.obs.get("base_y", 0) < 650
        ):
            check_ctx["detail_x"] = view.obs["target_x"]
        if "ramp_path" in view.obs:
            check_ctx["aim_x"] = view.obs["aim_x"]
        local_score = None
        if (
            view.ctx.get("lock_landmark")
            and not view.recheck
            and view.lock.can_verify_locally(
                view.obs, view.pose, view.generation, view.support
            )
        ):
            # No cached decision. Compare the locked region on a second fresh image.
            try:
                local_score = c.vision.landmark_support(
                    view.lock.last_view, current_image, view.obs["target_x"]
                )
            except Exception:
                local_score = None
            run.check()
        if local_score is not None and local_score >= 0.80:
            with c.lock:
                run.check()
                run.telemetry.cloud["local_checks"] += 1
                run.record(
                    "local_view",
                    stamp=current_stamp,
                    support=view.support,
                    score=local_score,
                )
                run.mark("DINOv2 双帧核对已锁定地标 · 省去重复看图")
        else:
            if view.archive:
                run.sample_image(
                    current_stamp,
                    current_image,
                    "vlnce",
                    review=("inspect_view", check_ctx),
                )
            proof = run.ask("inspect_view", check_ctx, [current_image])
            if view.ctx.get("lock_landmark"):
                view.lock.note_terrain(proof)
                view.lock.independent = bool(
                    proof["visible"]
                    and proof.get("ramp_path") == "none"
                    and not view.lock.terrain
                )
            if not proof["visible"]:
                view.obs = dict(
                    view.obs,
                    action="ambiguous",
                    instruction="Stop.",
                    target_visible=False,
                    evidence="单独查看实况未确认先前地标，不能沿旧图行走",
                )
            else:
                confirmation = None
                first = view.obs.get("ramp_path")
                if disputed_side(view.obs, proof):
                    # Keep the exact same aim. Do not tell the verifier
                    # which side was suggested, or supply earlier frames.
                    fresh_stamp, fresh = run.frame()
                    if fresh_stamp <= current_stamp or view.different(view.jpeg, fresh):
                        run.mark("通路复核需要新鲜稳定画面，重新观察")
                        return Refresh.RETRY
                    run.mark("核对侧面坡道与通路间距 · 保持停车")
                    confirm_ctx = dict(current=view.step, aim_x=view.obs["aim_x"])
                    if view.archive:
                        run.sample_image(
                            fresh_stamp,
                            fresh,
                            "vlnce",
                            review=("inspect_view", confirm_ctx),
                        )
                    confirmation = run.ask("inspect_view", confirm_ctx, [fresh])
                view.obs = corridor_check(view.obs, proof, confirmation)
                run.record(
                    "corridor",
                    aim_x=view.obs["aim_x"],
                    main=first,
                    confirmation=confirmation and confirmation.get("ramp_path"),
                    check=proof.get("ramp_path"),
                    side_verified=view.obs.get("side_verified", False),
                    issue=view.obs.get("corridor_issue"),
                )
