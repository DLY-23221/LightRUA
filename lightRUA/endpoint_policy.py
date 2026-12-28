"""Resolve proximity from local measurements and identity from the current observation."""

import math
import time

import instance
import intent
from exploration import bearing
from navigation import landmark_goal


def scale_review(run, goal, pose, *, projection=None):
    """Continuous optical approach with an explicit, non-metric stop goal."""
    tracker = run.box_flow if run.park_box else run.growth if run.park_scale else None
    return bool(
        tracker
        and run.growth_origin
        and (not run.approach_watch or run.approach_watch.review_only)
        and not run.park_watch
        and not run.picture_ids
        and run.vicinity_goal(goal)
        and (projection is not None or tracker.nearby(run.growth_origin.distance(pose)))
    )


def stationary_track(last, first, origin, stamp, pose):
    # Bridge braking latency once, then require new evidence at the same stop.
    return bool(
        last is not None
        and first is not None
        and 0 <= first - last <= 3
        and 0 <= stamp - first <= 30
        and origin.distance(pose) <= 0.10
        and abs(math.remainder(origin.yaw - pose.yaw, math.tau)) < 0.09
    )


def range_source(run, goal, pose, stamp, jpeg):
    """Choose who measures proximity before seeing any language-model answer."""
    if run.picture_ids or not run.vicinity_goal(goal):
        return "semantic", None
    if (
        run.park_watch
        and run.growth
        and run.park_watch.distance(pose) <= 1.55
        and run.park_watch.origin.distance(pose) >= 1
        and run.growth.stop_component(jpeg)
    ):
        return "map_growth", None
    if run.park_box and run.box_flow:
        # Only bridge braking latency on the first view. A second view is
        # already gated by the same-pose, same-session stationary check.
        first, origin = run.park_projection or (
            run.local_range_stamp if run.j.confirmed else stamp,
            pose,
        )
        if not stationary_track(run.box_flow.stamp, first, origin, stamp, pose):
            return "semantic", None
    if (
        run.park_scale
        and run.growth
        and run.growth_origin
        and not run.park_watch
        and (not run.approach_watch or run.approach_watch.review_only)
        and run.growth.stamp is not None
        and run.observation_rgb
        and run.observation_rgb[0] == stamp
    ):
        first, origin = run.park_projection or (stamp, pose)
        if stationary_track(run.growth.stamp, first, origin, stamp, pose):
            projection = run.growth.motion_projection(run.observation_rgb[1], pose)
            if projection:
                run.park_projection = (first, origin)
                run.record(
                    "stop_projection",
                    stamp=stamp,
                    source="motion_scale",
                    paired_frames=len(run.growth.metric_views),
                    **vars(projection),
                )
                return "motion_scale", projection
    if (
        run.park_box
        and run.box_flow
        and run.growth_origin
        and not run.park_watch
        and run.observation_rgb
        and run.observation_rgb[0] == stamp
    ):
        projection = run.box_flow.stop_projection(
            run.observation_rgb[1], run.growth_origin.distance(pose)
        )
        if projection and scale_review(run, goal, pose, projection=projection):
            run.park_projection = (first, origin)
            run.record("stop_projection", stamp=stamp, **vars(projection))
            return "projected", projection
        align = run.box_flow.stop_alignment(
            run.observation_rgb[1], run.growth_origin.distance(pose)
        )
        if align and scale_review(run, goal, pose, projection=align):
            run.park_projection = (first, origin)
            run.record(
                "stop_projection",
                stamp=stamp,
                source="track_alignment",
                **vars(align),
            )
            return "track_alignment", align
    if scale_review(run, goal, pose):
        return "optical", None
    return "semantic", None


def foreground_stop(run, obs, pose, generation, recheck):
    # A low object need not fill the vertical field. Only nominate a
    # candidate at rest. A second, current-only exposure must match.
    box = obs.get("target_box")
    if not instance.pixel_box(box, obs.get("target_x")):
        return False
    height = box[3] - box[1]
    low = (
        110 <= height < 300
        and box[2] - box[0] >= 90
        and box[1] >= 550
        and intent.endpoint_kind(run.j.current["goal"]) == "approach"
    )
    lock = run.executive.landmark
    # A first goal can already be at our feet. Require the same low
    # object after a genuine pivot, in the same odometry frame.
    paired = False
    if (
        low
        and pose
        and lock.last_ray
        and lock.identity
        and lock.last_base >= 850
        and not run.j.index
        and not run.j.previous_place
    ):
        last, ray, epoch = lock.last_ray
        paired = (
            epoch == generation
            and last.distance(pose) <= 0.25
            and abs(math.remainder(last.yaw - pose.yaw, math.tau)) >= math.radians(12)
            and abs(math.remainder(bearing(pose, obs["target_x"]) - ray, math.tau))
            <= math.radians(18)
        )
    return bool(
        (run.stops or low)
        and not recheck
        and not run.parked_goal()
        and not run.j.confirmed
        and not run.trail.active
        and obs.get("semantic")
        and not obs.get("local")
        and obs.get("action") in ("navigate", "arrived")
        and obs.get("target_visible")
        and obs.get("target_identity")
        and obs.get("target_consistent")
        and 850 <= obs.get("base_y", 0) < 1000
        and abs(obs["base_y"] - box[3]) <= 50
        and (height >= 300 or low)
        and box[3] < 1000
        and grounded_stop(
            run, obs, pose, generation, recheck, foreground=True, paired=paired
        )
    )


def grounded_stop(
    run, obs, pose, generation, recheck, *, foreground=False, paired=False
):
    """A measured approach and a combined positive observation at rest."""
    ex = run.executive
    if not (
        run.drive
        and run.c.authorized
        and (run.sent or paired)
        and pose
        and generation == run.c.feedback.track.generation
        and run.c.feedback.track.view(time.monotonic())["still"]
    ):
        return False
    if (
        run.picture_ids
        or not run.vicinity_goal(run.j.current["goal"])
        or not (ex.landmark.identity or foreground)
    ):
        return False
    if not (
        obs.get("target_consistent")
        and 0 < obs.get("target_x", 0) < 1000
        and (paired or ex.left_previous(pose, generation))
    ):
        return False
    if obs.get("near_ramp") or obs.get("ramp_path", "none") != "none":
        return False
    if run.parked_goal():
        return bool(
            obs.get("endpoint")
            and run.park_scale
            and run.growth
            and run.growth.rapid_expansion
            and not run.park_watch
        )
    return bool(
        (run.stops or foreground)
        and not recheck
        and obs.get("semantic")
        and not obs.get("local")
        and (foreground or obs.get("proximity") == "near")
    )


def resolve_semantics(proof):
    """Only a positive identity and nearby location can nominate a visit."""
    if "same_visible" not in proof:
        return proof  # old recorded answers
    return dict(
        proof,
        near_same=bool(
            proof["same_visible"]
            and proof.get("proximity") == "near"
            and 0 < proof["target_x"] < 1000
        ),
    )


def read_endpoint(run, goal, identity, pose, stamp, jpeg, pending, detail):
    """Fuse pose-paired observations without dispatching a motion skill."""
    # The follow-up is current-only. No departure photo or suggested result.
    source, projection = (
        range_source(run, goal, pose, stamp, jpeg)
        if run.parked_goal()
        else ("semantic", None)
    )
    if (
        pending
        and run.j.confirmed
        and pending.range_source == "foreground"
        and pending.location
    ):
        source, projection = "foreground", None
    identity_only = source != "semantic"
    run.record(
        "endpoint_policy",
        stamp=stamp,
        source=source,
        confirming=bool(run.j.confirmed),
    )
    if detail and run.local_range_stamp is not None and not identity_only:
        # Losing the measured range in recovery cannot open a semantic shortcut.
        changed = True
    else:
        changed = bool(pending and run.j.confirmed and pending.range_source != source)
    if (
        changed
        and pending
        and projection
        and pending.location
        and {source, pending.range_source} == {"projected", "track_alignment"}
    ):
        # A bottom edge can become visible as braking blur clears. An
        # agreeing projection ties both observations to the same tracked box.
        changed = not projection.agrees(*pending.location)
    if changed:
        proof = dict(
            near_same=False,
            target_x=0,
            base_y=0,
            evidence="停车后接近证据发生变化",
        )
    elif (
        source == "track_alignment"
        and pending
        and run.j.confirmed
        and pending.location
        and projection.agrees(*pending.location)
    ):
        # The current exposure was independently registered to the
        # final moving patch. Reuse only the instance label, never a
        # previous motion command, scene or unverified arrival.
        proof = dict(
            same_visible=True,
            target_x=round(projection.center / 0.384),
            base_y=round(projection.bottom / 0.216),
            evidence="新画面与接近过程中的同一目标区域连续匹配",
        )
        run.record(
            "endpoint_continuity",
            stamp=stamp,
            first=pending.first_stamp,
            source=source,
        )
    else:
        target = dict(
            goal=goal,
            required_appearance=identity,
            current_only=True,
        )
        if identity_only:
            target["identity_only"] = True
        else:
            target["separate_identity"] = True
        if not identity_only and detail:
            target["endpoint_dispute"] = (
                "仅按当前全图辨认原目标，区分主体与遮挡或背景。裁剪仅用于认物，结合全图透视和接地点判断是否还需明显接近。"
            )
        if detail and detail[-1]:
            target["detail_x"] = detail[-1]
        proof = run.ask("inspect_endpoint", target, [jpeg])
    if not identity_only:
        proof = resolve_semantics(proof)
    if identity_only and not changed:

        def aligned(image):
            x, y = proof["target_x"], proof["base_y"]
            if source == "foreground":
                return bool(x and y >= 800)  # paired box check below
            if source == "map_growth":
                return run.growth.supports_stop(jpeg, x, y)
            if projection:
                return projection.agrees(x, y)
            if run.park_box:
                return run.box_flow.supports_stop(image, x, y)
            return run.growth.supports_stop(image, x, y, strict=True)

        aligned_identity = bool(
            proof["same_visible"]
            and run.observation_rgb
            and run.observation_rgb[0] == stamp
            and aligned(run.observation_rgb[1])
        )
        proof = dict(proof, near_same=aligned_identity)
        if not aligned_identity:
            proof["evidence"] = (
                "当前实例或位置与连续接近记录不一致 · " + proof["evidence"]
            )
    if pending and run.j.confirmed and pending.location and proof["near_same"]:
        first_x, first_y = pending.location
        if (
            abs(proof["target_x"] - first_x) > 120
            or abs(proof["base_y"] - first_y) > 160
            or (not run.vicinity_goal(goal) and proof["base_y"] < 620)
        ):
            proof = dict(proof, near_same=False, evidence="两帧近景目标位置不一致")
    # A negative legacy near_same has no independent identity information.
    # Preserve visible-but-distant instances for the recovery planner.
    visible = proof.get("same_visible", True if proof["near_same"] else None)
    proximity = proof.get("proximity", "near" if proof["near_same"] else "uncertain")
    obs = dict(
        scene=run.telemetry.scene,
        registered_x=round(projection.center / 0.384)
        if source == "track_alignment"
        else None,
        scale_confirmed=identity_only and source != "foreground" and proof["near_same"],
        endpoint=True,
        action="arrived" if proof["near_same"] else "ambiguous",
        target_visible=visible,
        target_consistent=visible if not identity_only else proof["near_same"],
        split_observation="proximity" in proof,
        proximity=proximity,
        target_identity=identity,
        target_x=proof["target_x"],
        base_y=proof["base_y"],
        instruction="Stop.",
        evidence=proof["evidence"],
        match=0,
        aim_x=500,
    )
    run.record(
        "endpoint_check",
        stamp=stamp,
        approach_stamp=None,
        source=source,
        identity=visible,
        distance=proximity,
        **proof,
    )
    return obs, source


def check_stalled_endpoint(run):
    # A progress stop is also a segment boundary. Inspect before changing the view.
    lock = run.executive.landmark
    if not (
        run.drive
        and run.sent
        and run.rotated
        and not run.exit_conflict
        and run.j.current["kind"] == "go"
        and not run.trail.active
        and lock.last_ray
        and lock.identity
        and not run.j.confirmed
        and run.executive.retries["停车观察"] < 2
    ):
        return False
    run.executive.retries["停车观察"] += 1
    run.record("stall_observe", identity=lock.identity)
    track = run.c.feedback.track
    if run.instance_key and track.view(time.monotonic())["still"]:
        run.tracked_stamps(track.generation)
    return True


def tracked_stamps(run, generation):
    """Run once at a stopped endpoint. Never seed a new track after loss."""
    if not run.instance_key or run.instance_key[:2] != (run.j.index, generation):
        return set()
    if run.instance_support is None:
        run.instance_support = set()
        frames, run.instance_frames = run.instance_frames, []
        if len(frames) >= 4:
            start = time.perf_counter()
            try:
                result = instance.trace(frames, run.instance_key[2])
                result["recovered"] = instance.recover_refs(frames, result["track"])
            except Exception as exc:
                result = dict(end="unavailable", track=[], error=type(exc).__name__)
            run.check()
            run.record(
                "instance_trace",
                ms=round((time.perf_counter() - start) * 1000),
                frames=len(frames),
                **result,
            )
            if len(result["track"]) >= 4:
                run.instance_support = {p["stamp"] for p in result["track"]}
                run.instance_support.update(result.get("recovered", []))
    return run.instance_support


def endpoint_candidate(run, obs, pose, generation, stamp, jpeg, weak):
    """At STOP only. Recover a close lateral view without crediting an old image."""
    lock = run.executive.landmark
    if not (
        run.drive
        and run.c.authorized
        and run.sent
        and (run.stops or run.rotated)
        and pose
        and lock.last_ray
        and lock.last_ray[2] == generation
        and lock.identity
        and run.trail.generation == generation
        and not run.j.confirmed
        and not run.picture_ids
        and not run.trail.active
        and (
            weak
            or obs["action"] in ("help", "ambiguous")
            or (obs.get("semantic") and not obs["target_visible"])
        )
        and lock.last_ray[0].distance(pose) >= 0.6
    ):
        return
    key = (
        run.j.index,
        generation,
        round(pose.x * 3),
        round(pose.y * 3),
        round(pose.yaw * 3),
    )
    if key in run.endpoint_checks:
        return

    def candidate(supported):
        return instance.select_reference(
            run.approach_frames, run.j.index, generation, stamp, pose, supported
        )

    track = run.c.feedback.track
    sample = candidate(set())
    if not sample or not track.view(time.monotonic())["still"]:
        return
    supported = run.tracked_stamps(generation)
    if supported:
        sample = candidate(supported)
    if track.generation != generation or not track.view(time.monotonic())["still"]:
        return
    t, img = sample
    run.endpoint_checks.add(key)
    ctx = dict(
        goal=landmark_goal(run.j.current["goal"]),
        required_appearance=lock.identity,
        separate_identity=True,
    )
    proof = resolve_semantics(run.ask("inspect_endpoint", ctx, [jpeg, img]))
    run.check()
    run.record(
        "endpoint_check",
        stamp=stamp,
        approach_stamp=t,
        tracked=t in supported,
        source="reference",
        identity=proof.get("same_visible"),
        distance=proof.get("proximity"),
        **proof,
    )
    candidate = dict(
        obs, action="ambiguous", instruction="Stop.", evidence=proof["evidence"]
    )
    if proof.get("same_visible") and proof.get("target_x"):
        candidate.update(
            target_visible=True,
            target_consistent=True,
            target_identity=lock.identity,
            target_x=proof["target_x"],
            base_y=proof["base_y"],
            proximity=proof["proximity"],
            split_observation=True,
        )
    if not proof["near_same"]:
        return candidate
    return dict(
        candidate,
        action="arrived",
        match=0,
        target_identity=lock.identity,
        target_visible=True,
        target_consistent=True,
        target_x=proof["target_x"],
        base_y=proof["base_y"],
        endpoint=True,
    )
