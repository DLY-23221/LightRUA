"""Reacquire a measured route or change its first leg, without issuing motion."""

from copy import copy
import math

import route_alignment
from near_field import MAX_AGE
from route_grid import GridGuide, path_id
from run_contracts import MissionDeferred, NEW_VIEW
from spatial import retrace
from trail import Mark, paired_pose


def _alternative(r, guide, pose):
    """Mask one approach for this search only. A failed pivot is not a wall."""
    end = guide.path[-1]
    if (
        not r.grid
        or r.grid_step != r.j.index
        or r.route_attempts >= 3
        or not end.node
        or end.node != r.j.destination()
        or retrace(r.route_text())
        or pose.distance(end.pose) <= 1.0
        or r.c.db.spatial.closed(r.site, [r.here, end.node])
    ):
        return
    r.project_survey(pose)
    target = guide.lookahead(pose, 0.75)
    angle = math.atan2(target.y - pose.y, target.x - pose.x)
    # Temporary exclusions are local to one junction and task. They must
    # survive a manual resume but never enter the site's traversability graph.
    scope = r.j.index, r.trail.generation
    r.failed_exits[:] = [
        row for row in r.failed_exits if row[0] == scope and row[1].distance(pose) < 0.4
    ]
    if not any(
        abs(math.remainder(angle - a, math.tau)) < math.radians(18)
        for _, _, a in r.failed_exits
    ):
        r.failed_exits.append((scope, pose, angle))
    grid = copy(r.grid)
    grid.excluded = r.grid.excluded.copy()
    for _, origin, heading in r.failed_exits:
        grid.exclude(
            (origin.x + 0.65 * math.cos(heading), origin.y + 0.65 * math.sin(heading))
        )
    candidate = GridGuide.make(grid, Mark(-1000, pose, None), end, guide.refine_goal)
    if not candidate:
        return
    first = candidate.lookahead(pose, 0.75)
    yaw = math.atan2(first.y - pose.y, first.x - pose.x)
    # A change in sampling density alone is not a second exit.
    if all(
        abs(math.remainder(yaw - a, math.tau)) >= math.radians(18)
        for _, _, a in r.failed_exits
    ):
        candidate.grid = r.grid
        return candidate


def recover(r, stamp, *, pivot):
    """Route progress was lost or a forward command was interrupted and cleared."""
    c = r.c
    r.await_stop()
    if not c.authorized:
        r.wait_authorization()
    r.close_continuation()
    fresh, _ = r.frame_after(stamp)
    with c.lock:
        r.check()
        guide, track = r.trail.active, c.feedback.track
        if c.motor:
            now = r.clock.monotonic()
            if c.worker is not r or c.motor.moving or not 0 <= now - fresh < MAX_AGE:
                raise MissionDeferred("重定位需要当前停车位置的新观测")
            c.feedback.guard(now)
            if not track.ready(now):
                raise MissionDeferred("重定位前底盘未停稳")
        pose = paired_pose(track, fresh)
        if (
            not c.authorized
            or not guide
            or not pose
            or fresh <= stamp
            or track.generation != r.trail.generation
            or c.feedback.expected_stop is not None
            or c.db.spatial.closed(r.site, [r.here, *guide.nodes()])
        ):
            raise MissionDeferred("无法从停车位置重新配对路线")
        hint = guide.hint(pose)
        edge = (r.j.index, path_id(guide), guide.path[guide.target].id)
        aligned = abs(hint["turn_deg"]) < 35
        on_leg = guide.on_current_edge(pose)
        old = path_id(guide)
        reason = "对准未收敛" if pivot else "行进中近场制动"
        candidate = None
        if not hint["near"] and not (pivot and aligned and on_leg):
            candidate = _alternative(r, guide, pose)
        if candidate:
            r.route_attempts += 1
            r.trail.active = candidate
            r.survey_plan(candidate)
            r.record(
                "grid_replan",
                reason=reason,
                attempt=r.route_attempts,
                excluded=None,
                points=[[m.pose.x, m.pose.y] for m in candidate.path],
            )
            action = "从停车位置改走另一条已知通路"
        elif hint["near"] or (on_leg and (not pivot or aligned)):
            action = "重新定位当前路标"
            route_alignment.reset(guide)
        elif on_leg and edge not in r.reoriented:
            # Fresh reference after a failed alignment. One re-acquisition
            # per measured edge, never repeated by asking for another frame.
            r.reoriented.add(edge)
            route_alignment.reset(guide)
            action = "从实测航向重新对准当前路标"
        else:
            r.record("alignment_deferred", reason=reason, path_id=old, stamp=fresh)
            raise MissionDeferred("当前方向无进展且未找到其他已知通路")
        r.route_miss = r.hint = r.hint_pose = r.j.confirmed = r.telemetry.guidance = (
            None
        )
        r.route_exhausted = r.rotated = r.route_hit = r.grid_deviation = False
        r.stops = r.executive.alignments = 0
        r.executive.replan = dict(reason=reason, action=action, result="已重定位")
        r.record(
            "route_recovery",
            pivot=pivot,
            reason=reason,
            action=action,
            stamp=fresh,
            pose=vars(pose),
            before=old,
            after=path_id(r.trail.active),
            turn_deg=hint["turn_deg"],
        )
        r.mark(action)
    return NEW_VIEW if candidate else None
