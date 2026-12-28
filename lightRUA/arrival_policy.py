"""Promote a candidate into a pending verification, never a completed visit."""

import time

from planner import arrival_edge, distance_review, local_goal
from run_contracts import EndpointReview


def judge_arrival(run, view):
    """Called only for a visual go step with an arrived candidate."""
    reason = _invalid_candidate(run, view)
    if reason is None:
        reason = _review_candidate(run, view)
    if reason:
        reason = f"{reason}。本段终点是{view.step['goal']}。若仍在远处，按当前可见通路重新规划。"
        with run.c.lock:
            run.check()
            run.record(
                "arrival_rejected",
                reason=reason,
                match=view.obs["match"],
                stamp=view.stamp,
            )
        view.obs = dict(
            view.obs, action="ambiguous", instruction="Stop.", evidence=reason
        )


def _invalid_candidate(run, view):
    if view.ctx.get("left_previous") is False:
        return "尚未离开上一站"
    if run.j.previous_place and view.obs["match"] == run.j.previous_place:
        return "匹配到上一站，不能用上一站证明抵达新目标"
    if not view.obs.get("target_visible"):
        return "本段目标未在当前画面中确认可见"
    if (
        view.parked
        and run.j.confirmed
        and run.local_range_stamp == run.j.confirmed[1]
        and not view.obs.get("scale_confirmed")
    ):
        return "第二帧未能同时确认同一近景及观察位置"


def _review_candidate(run, view):
    if view.obs.get("entry_boundary") and not run.j.confirmed:
        _pending(run, view, source="threshold", entry=dict(view.obs))
    elif view.obs.get("scale_confirmed") and (
        not run.j.confirmed or run.j.confirmed[1] == run.local_range_stamp
    ):
        _measured_stop(run, view)
    elif run.j.confirmed:
        if (
            not view.dest
            and view.ctx.get("lock_landmark")
            and view.obs["match"] in view.choices
        ):
            with run.c.lock:
                run.check()
                view.obs = run.stable_arrival(
                    view.obs, view.stamp, view.pose, view.generation, view.support
                )
    else:
        source = _combined_source(run, view)
        if not source:
            return _unmeasured(run, view)
        if not view.parked:
            run.park_goal("semantic_stop")
        run.record("combined_stop", stamp=view.stamp, source=source)
        run.near_stamp = view.stamp
        _pending(
            run,
            view,
            source="foreground" if source == "foreground" else "semantic",
            locate=True,
        )


def _pending(run, view, *, source="semantic", after=None, locate=False, entry=None):
    run.endpoint_pending = EndpointReview(
        run.j.index,
        view.stamp,
        view.generation,
        view.pose,
        view.stamp if after is None else after,
        (view.obs["target_x"], view.obs["base_y"]) if locate else None,
        range_source=source,
        entry=entry,
    )


def _combined_source(run, view):
    if view.dest or view.guide or not view.ctx.get("lock_landmark"):
        return
    # Parked views are already tied to the same generation and measured stop.
    # A distant departure thumbnail is not a metric range measurement.
    if (
        view.parked
        and view.obs.get("split_observation")
        and view.obs.get("proximity") == "near"
        and view.obs.get("target_consistent")
        and run.vicinity_goal(view.step["goal"])
        and not run.picture_ids
    ):
        return "semantic"
    if view.weak:
        return
    if view.obs.get("foreground"):
        return "foreground"
    if run.grounded_stop(view.obs, view.pose, view.generation, view.recheck):
        return "visual_growth" if view.parked else "model_stop"


def _measured_stop(run, view):
    if view.source != "map_growth":
        run.record(
            "scale_proximity",
            source=view.source
            if view.source != "optical"
            else "box_flow"
            if run.park_box
            else "visual_growth",
            stamp=view.stamp,
            travel_m=round(run.growth_origin.distance(view.pose), 2),
            heights=[
                run.box_flow.initial_height,
                float(run.box_flow.box[3]),
            ]
            if run.park_box
            else [run.growth.seed[2], run.growth.last[2]],
            confirming=bool(run.j.confirmed),
        )
    else:
        run.record(
            "local_proximity",
            stamp=view.stamp,
            remaining_m=round(run.park_watch.distance(view.pose), 2),
            confirming=bool(run.j.confirmed),
        )
    if not run.j.confirmed:
        run.local_range_stamp = run.near_stamp = view.stamp
        _pending(
            run,
            view,
            source=view.source,
            locate=view.source in ("track_alignment", "projected"),
        )


def _unmeasured(run, view):
    """Independent observation only where the first one supplied no parking range."""
    current_stamp, current_image = run.frame()
    if current_stamp <= view.stamp or view.different(view.jpeg, current_image):
        return "缺少新鲜稳定的到达核验画面"
    target = dict(goal=view.step["goal"])
    if view.lock.identity:
        target["required_appearance"] = view.lock.identity
    if view.archive:
        run.sample_image(
            current_stamp, current_image, "vlnce", review=("inspect_arrival", target)
        )
    proof = run.ask("inspect_arrival", target, [current_image])
    with run.c.lock:
        run.check()
        run.record(
            "arrival_check", goal=view.step["goal"], stamp=current_stamp, **proof
        )
    if proof["proximity"] != "near":
        return _distance_dispute(run, view, proof)
    run.near_stamp = view.stamp
    if view.obs.get("endpoint") or (
        view.obs.get("semantic") and view.lock.identity and view.pose and run.rotated
    ):
        _pending(run, view, after=current_stamp)


def _distance_dispute(run, view, proof):
    c = run.c
    edge = arrival_edge(view.obs, proof)
    if edge and view.step["kind"] == "go" and not view.dest and not view.guide:
        view.obs = dict(view.obs, arrival_edge=edge)
    reason = "独立实况未确认已到近处 · " + proof["evidence"]
    ex = run.executive
    if (
        run.drive
        and c.authorized
        and not view.dest
        and not view.guide
        and view.obs.get("semantic")
        and view.obs.get("target_consistent")
        and view.obs.get("target_visible")
        and view.lock.identity
        and proof["proximity"] == "distant"
    ):
        view.obs = dict(view.obs, distance_conflict=True)
    if (
        view.obs.get("distance_conflict")
        and not run.short_forward()
        and not run.stops
        and ex.translation_requested
        and not view.lock.arrival_ray
        and not view.weak
        and not view.obs.get("near_ramp")
        and view.obs.get("ramp_path", "none") == "none"
        and not ex.retries["近景接近"]
        and c.feedback.track.view(time.monotonic())["still"]
    ):
        plan = distance_review(view.obs, proof)
        if plan and plan.get("degrees") and not ex.retries["近景对准"]:
            view.obs = dict(view.obs, distance_turn=plan["degrees"])
        elif plan and plan.get("centered"):
            # A single approach by the normal policy, never
            # a velocity from the verifier or a completed leg.
            view.obs = local_goal(
                dict(
                    view.obs,
                    proximity="distant",
                    distance_approach=True,
                    evidence=reason,
                ),
                view.ctx,
            )
            reason = None
    return reason
