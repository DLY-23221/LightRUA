"""Measure turn progress from the next paired pose, including after a brake."""

from dataclasses import dataclass

STALLED = "路线原地对准未收敛，需重新定位或重规划"


@dataclass
class Alignment:
    target: tuple[int, int, bool]
    best: float
    pending: float | None = None


def reset(guide):
    guide.alignment = None
    guide.turns = 0


def stalled(guide):
    return guide.turns >= 2


def needs_recovery(guide, hint):
    return stalled(guide) and abs(hint["turn_deg"]) >= 35


def _target(guide, hint):
    # At a terminal pose the heading denotes the saved view, not its bearing.
    return guide.cursor, guide.target, hint["near"]


def issued(guide, hint, stamp):
    target = _target(guide, hint)
    if not guide.alignment or guide.alignment.target != target:
        reset(guide)
        guide.alignment = Alignment(target, abs(hint["turn_deg"]))
    guide.alignment.pending = stamp


def update(guide, hint, stamp):
    """Consume a turn once. Repeated frames and unexecuted plans cost nothing."""
    state = guide.alignment
    if state is None:
        return
    if state.target != _target(guide, hint):
        reset(guide)
        return
    if state.pending is None or stamp <= state.pending:
        return
    state.pending = None
    error = abs(hint["turn_deg"])
    # Match the nominal 3° tolerance of Turn.update. Compare against the best
    # residual, so oscillating away and back does not replenish the budget.
    gain = state.best - error
    if error < 35:
        # A later detour on the same long leg starts a new alignment.
        reset(guide)
    elif gain >= 3:
        state.best = error
        guide.turns = 0
    else:
        guide.turns += 1
    return {
        "frame": hint["frame"],
        "error_deg": error,
        "gain_deg": gain,
        "no_progress": guide.turns,
        "stalled": stalled(guide),
    }


def _last_command(track):
    commands = (track.record or {}).get("turn_commands")
    return commands[-1][0] if commands else None


def align(run, stamp):
    """Keep the motion gate in execute_turn. A partial turn also needs feedback."""
    c = run.c
    with c.lock:
        run.check()
        guide, hint = run.trail.active, run.hint
        track = c.feedback.track
        before = _last_command(track)
    completed = False
    try:
        completed = run.tools.call("turn_relative", hint["turn_deg"])
    finally:
        with c.lock:
            last = _last_command(track)
            sent = last is not None and last != before
            if (
                c.valid(run.v)
                and (c.worker is None or c.worker is run)
                and c.feedback.track is track
                and run.trail.active is guide
                and run.trail.generation == track.generation
                and (completed or sent)
            ):
                issued(guide, hint, max(stamp, last) if sent else stamp)
