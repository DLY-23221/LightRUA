"""Stopped-boundary decisions; no motion commands, no cached verdicts."""

import math
import re
from planner import local_goal
from vocabulary import category, query_label


def route_endpoint(context, anchor, ranking):
    dest = context.get("destination")
    route = context.get("route") or {}
    if (
        context["current"]["kind"] not in ("return", "revisit")
        or not dest
        or dest != anchor
        or not route.get("near")
        or route.get("goal_distance_m", 99) > 0.6
    ):
        return
    scores = dict(ranking)
    value = scores.get(dest, 0)
    if value < 0.90 or any(
        value - other < 0.06 for node, other in scores.items() if node != dest
    ):
        return
    return dict(
        scene=f"历史地点 {dest}",
        action="arrived",
        instruction="Stop.",
        match=dest,
        evidence="里程进入终点范围，几何锚点与本地视觉检索一致",
        local=True,
    )


def visible_start(context, hit):
    """Only single, unambiguous, distant detections of a bare category at launch."""
    from vocabulary import NAMES

    step = context["current"]
    if not (
        step["kind"] == "go"
        and hit
        and not hit.get("tiled")
        and hit["score"] >= 0.60
        and hit["label"] in NAMES.values()
        and not re.search(
            r"刚才|上次|之前|刚刚|原来|那个|那把|那棵|那台|那座|重访|走回|回到|再去|左前方|右前方",
            step["goal"],
        )
        and category(step["goal"]) == hit["label"]
        and 310 <= hit["x"] <= 660
        and hit["box"][3] < 560
        and not any(
            context.get(k)
            for k in (
                "locked_identity",
                "exit_landmark",
                "relocalize",
                "route",
                "stops",
                "short_forward_and_stop",
                "destination",
                "map_hint",
                "prior_sighting",
                "recheck",
                "explore",
            )
        )
    ):
        return
    return local_goal(
        dict(
            scene="前方可见 " + hit["label"],
            goal_en=hit["label"],
            match=0,
            evidence="本地唯一远处候选，仅引导接近",
            target_identity=hit["label"],
            target_consistent=True,
            proximity="distant",
            target_x=hit["x"],
            target_box=hit["box"],
            base_y=hit["box"][3],
            local=True,
        ),
        context,
    )


def known_observation(context, hit, instance):
    step = context["current"]
    angle = context.get("map_hint", {}).get("bearing_deg")
    if not (
        instance
        and hit
        and step["kind"] == "go"
        and angle is not None
        and hit["label"] == category(step["goal"])
        and hit["score"] >= 0.40
        and abs(angle - 0.1 * (500 - hit["x"])) <= 10
        and hit["box"][3] < 600
        and not any(
            context.get(k)
            for k in (
                "locked_identity",
                "exit_landmark",
                "relocalize",
                "route",
                "stops",
                "short_forward_and_stop",
                "destination",
            )
        )
    ):
        return
    label = hit["label"]
    return local_goal(
        dict(
            scene=f"本机识别 {label}",
            goal_en=label,
            match=0,
            evidence="本地实例与多视角方位一致，保留目标前方停靠空间",
            target_identity=str(instance),
            target_consistent=True,
            proximity="distant",
            target_x=hit["x"],
            target_box=hit["box"],
            base_y=hit["box"][3],
            local=True,
        ),
        context,
    )


def arrived_node(action, match, destination, guided):
    """A matched landmark seen from a distance is not a current position."""
    return (
        None
        if guided and action == "navigate" and destination and match == destination
        else match
    )


def final_instruction(hint, destination, obs, label):
    """Re-use the verified English noun only on the last edge of that object."""
    if not (
        hint
        and label
        and destination
        and not hint.get("near")
        and hint.get("next_place") == destination
        and hint.get("frames_left") == 0
        and hint.get("goal_distance_m", 99) <= 2.6
        and abs(hint.get("turn_deg", 180)) < 35
        and obs.get("action") == "navigate"
        and obs.get("match") == destination
        and obs.get("target_visible")
        and obs.get("target_consistent")
        and isinstance(obs.get("target_x"), (float, int))
        and abs(0.1 * (500 - obs["target_x"]) - hint["turn_deg"]) < 16
    ):
        return
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 ,’'()/.-]*", label)
        or re.search(
            r"\b(?:stop|move|walk|turn|ignore|reverse|backward|blocked|wait|unsafe|cannot|unreachable|unknown|go|proceed|avoid|instead)\b",
            label,
            re.I,
        )
        or label == "the recorded waypoint"
    ):
        return
    return f"Walk to the open space in front of {label} and stop."


def diverging(origin, pose, end):
    """Reobserve a terminal approach that turns out of the bound goal's view."""
    if pose.distance(end) <= 0.8 or origin.distance(end) > 2.6:
        return False

    def angle(p):
        return abs(
            math.remainder(math.atan2(end.y - p.y, end.x - p.x) - p.yaw, math.tau)
        )

    return (
        angle(origin) < math.radians(35)
        and angle(pose) > math.radians(40)
        and angle(pose) - angle(origin) > math.radians(20)
    )


def bound_revisit(ctx, hit, label, located):
    """A visible target on a localized final edge can guide approach only."""
    route = ctx.get("route") or {}
    dest = ctx.get("destination")
    if not (
        located
        and dest
        and label
        and hit
        and ctx["current"]["kind"] == "revisit"
        and not ctx.get("stops")
        and not ctx.get("relocalize")
        and not route.get("can_align")
        and route.get("goal_distance_m", 0) >= 0.8
        and hit["label"] == query_label(ctx["current"]["goal"])
        and re.search(r"\b" + re.escape(hit["label"]) + r"\b", label, re.I)
        and hit["score"] >= 0.30
        and hit["box"][3] < 600
        and abs(0.1 * (500 - hit["x"]) - route.get("turn_deg", 180)) < 10
    ):
        return
    subject = re.sub(r"^(?:red|white|black) ", "", hit["label"])
    color = r"\b(red|white|black) " + re.escape(subject) + r"\b"
    observed = re.search(color, hit.get("detected_label", hit["label"]), re.I)
    expected = re.search(color, label, re.I)
    if observed and expected and observed[1].lower() != expected[1].lower():
        return
    obs = dict(
        action="navigate",
        match=dest,
        target_consistent=True,
        target_visible=True,
        target_x=hit["x"],
        aim_x=hit["x"],
        base_y=hit["box"][3],
        semantic=True,
        scene=label,
        evidence="末段路标与已绑定目标方位一致，继续接近",
        local=True,
    )
    if instruction := final_instruction(route, dest, obs, label):
        return dict(obs, instruction=instruction)
