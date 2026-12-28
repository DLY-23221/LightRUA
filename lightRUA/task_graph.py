"""Local, finite skill planning. A plan predicts effects, never certifies a visit."""

from functools import lru_cache
from threading import Lock

RECOVERIES = ("restart_leg", "retreat", "scan_left", "scan_right")

# Preconditions, expected effects and the state to re-evaluate on failure.
CAPABILITIES = {
    "route_follow": (("located", "known"), "viewpoint", "route"),
    "observe_scene": (("viewpoint",), "visible", "identity"),
    "navigate": (("visible",), "visited", "viewpoint"),
    "explore": (("unknown",), "viewpoint", "coverage"),
    "refresh_pose": (("anchor",), "located", "registration"),
    "follow_person": (("person",), "tracking", "identity"),
    "turn_relative": (("heading",), "oriented", "odometry"),
    "face_landmark": (("located", "bearing"), "oriented", "bearing"),
    "move_to_view": (("located", "observer"), "viewpoint", "route"),
    "inspect_detail": (("recoverable",), "viewpoint", "identity"),
    **{name: (("recoverable",), "viewpoint", "replan") for name in RECOVERIES},
}


def interrupted(value):
    """A segment yielded control before carrying out its intended action."""
    return value is False or (
        isinstance(value, str) and value in ("recheck_course", "flank_review")
    )


def outcome(skill, value):
    """Interpret each skill's return contract identically in the tree and executor."""
    if (
        skill
        in (
            "observe_scene",
            "inspect_detail",
            "turn_relative",
            "face_landmark",
            "move_to_view",
        )
        and not value
    ):
        return "no_execution"
    if interrupted(value) or (skill in RECOVERIES and not value):
        return "partial_motion"
    # A normal LightNav segment returns None. A visit needs separate evidence.
    return "complete"


def valid_proposal(plan, facts, first):
    """Replay expected effects against current facts before accepting a plan."""
    if not isinstance(plan, (list, tuple)) or not plan or plan[0] != first:
        return False
    state = set(facts)
    for name in plan:
        if name not in (first, "observe_scene", "navigate") or name not in CAPABILITIES:
            return False
        pre, effect, _ = CAPABILITIES[name]
        if not state.issuperset(pre) or effect in state:
            return False
        state.add(effect)
    return "visited" in state


_lock = Lock()


def solve(facts, goal, available=None):
    keys = tuple(
        sorted(
            set(CAPABILITIES if available is None else available) & CAPABILITIES.keys()
        )
    )
    facts = frozenset(facts)
    if goal in facts:
        return []
    # Recovery checks a single, already ranked skill. A full solver cold
    # start here can starve the live heartbeat under the control lock.
    if len(keys) <= 1:
        if keys:
            pre, effect, _ = CAPABILITIES[keys[0]]
            if effect == goal and facts.issuperset(pre):
                return [keys[0]]
        return None
    with _lock:
        result = _solve(facts, goal, keys)
    return None if result is None else list(result)


@lru_cache(128)
def _solve(facts, goal, keys):
    import unified_planning.shortcuts as up

    p = up.Problem("skills")
    labels = {goal, *facts}
    for key in keys:
        pre, effect, _ = CAPABILITIES[key]
        labels.update((*pre, effect))
    f = {name: up.Fluent("has_" + name) for name in sorted(labels)}
    for name, var in f.items():
        p.add_fluent(var, default_initial_value=name in facts)
    for key in keys:
        pre, effect, _ = CAPABILITIES[key]
        action = up.InstantaneousAction(key)
        for required in pre:
            action.add_precondition(f[required])
        action.add_effect(f[effect], True)
        p.add_action(action)
    p.add_goal(f[goal])
    p.environment.credits_stream = None
    with up.OneshotPlanner(name="pyperplan") as engine:
        plan = engine.solve(p).plan
    return None if plan is None else tuple(a.action.name for a in plan.actions)


def graph(journey):
    """Precedence is mandatory. Reference edges bind to visits, not prompt text."""
    from planner import unique_target

    visits = []
    nodes = []
    for i, s in enumerate(journey.steps):
        kind = s["kind"]
        ref = unique_target(s["goal"], visits) if kind == "revisit" else None
        if kind == "go":
            visits.append((s["goal"], i))
        nodes.append(
            dict(
                step=i,
                depends=i - 1 if i else None,
                kind=kind,
                reference=ref,
                home=kind == "return",
                goal=s["goal"],
            )
        )
    return nodes
