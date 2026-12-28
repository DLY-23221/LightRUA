"""Short-lived recovery skills. A normal navigation episode never calls these."""

import math
import os

import harness
import experience
from dataclasses import dataclass

from odometry import wrap
from task_graph import interrupted
from trail import Mark, Pose, ViewpointGuide, viewpoint

LABELS = {
    "restart_leg": "沿本段实走路线返回出发观察位",
    "retreat": "退至来路观察位",
    "scan_left": "左侧换视角",
    "scan_right": "右侧换视角",
}


def retreat_edge(points, pose):
    # Use only the most recent continuous part of the arrival track.
    length = 0
    last = pose
    for m in reversed(points):
        length += last.distance(m.pose)
        last = m.pose
        d = last.distance(pose)
        if length > 1.45 or length - d > 0.15:
            return
        if d >= 0.65:
            return ViewpointGuide([Mark(-1, pose, None), m])
        if d > 0.25 and m.node:
            return


@dataclass
class Recovery:
    run: object
    generation: int
    origin: Pose
    reason: str
    failure: str = ""
    scan_yaw: float | None = None
    look_at: tuple[Pose, float] | None = None

    def failed(self, reason):
        self.failure = reason
        return False

    def stage(self, name):
        r = self.run
        with r.c.lock:
            r.check()
            r.executive.state = "重规划 · " + name
            r.record("replan_action", action=name)
            r.mark("临时任务 · " + name)

    def current(self):
        r = self.run
        with r.c.lock:
            r.check()
            track = r.c.feedback.track
            if r.c.authorized and self.generation == track.generation and track.rows:
                return Pose.from_row(track.rows[-1])

    def face(self, yaw):
        r = self.run
        remaining = 3
        while True:
            r.await_stop()
            pose = self.current()
            if not pose:
                return False
            delta = round(math.degrees(wrap(yaw - pose.yaw)))
            if abs(delta) <= 8:
                return True
            if not remaining:
                return self.failed("未达到观察航向")
            remaining -= 1
            angle = max(-90, min(90, delta))
            stamp, image = r.frame()
            if not self.current():
                return self.failed("里程或授权已变化")
            r.record("pivot_plan", degrees=angle, stamp=stamp)
            # execute_turn rechecks current scene, pose, stopped feedback and authority.
            r.hint_pose = pose
            r.reference = image
            if not r.execute_turn(angle):
                return self.failed("视角或转向条件变化")

    def restart_leg(self, guide):
        # Follow a frozen copy. New samples recorded during retrace cannot
        # become additional targets. Never translate backwards on blind RGB.
        self.stage(LABELS["restart_leg"])
        r = self.run
        for mark in guide.path[1:]:
            pose = self.current()
            if not pose:
                return self.failed("回退里程失效")
            distance = pose.distance(mark.pose)
            if distance <= 0.40:
                continue
            if distance > 1.45:
                return self.failed("实走记录存在间隔，重新定位")
            yaw = math.atan2(mark.pose.y - pose.y, mark.pose.x - pose.x)
            if not self.face(yaw):
                return self.failed(self.failure or "未对准来路")
            pose = self.current()
            if not pose:
                return self.failed("回退姿态失效")
            edge = ViewpointGuide([Mark(-1, pose, None), mark])
            result = r.move_to_view(edge, pose, self.generation, *r.frame())
            if not result or interrupted(result):
                return self.failed("回退短段未执行")
            r.await_stop()
            after = self.current()
            if (
                not after
                or after.distance(mark.pose) > 0.40
                or after.distance(pose) < 0.05
            ):
                return self.failed("回退进度不足，保留原任务")
        return self.face(guide.path[-1].pose.yaw)

    def perform(self, choice, guide):
        r = self.run
        if choice == "restart_leg" and guide:
            return self.restart_leg(guide)
        if choice in ("scan_left", "scan_right"):
            self.stage(LABELS[choice])
            return self.face(
                (self.origin.yaw if self.scan_yaw is None else self.scan_yaw)
                + math.radians(35 if choice == "scan_left" else -35)
            )
        if choice != "retreat" or guide is None:
            return self.failed("没有可执行的恢复动作")
        self.stage("转向来路")
        p = guide.path[-1].pose
        if not self.face(math.atan2(p.y - self.origin.y, p.x - self.origin.x)):
            return False
        pose = self.current()
        if not pose or pose.distance(self.origin) > 0.15:
            return self.failed("转向后偏离恢复起点")
        self.stage("沿实走轨迹用 LightNav 返回观察位")
        stamp, image = r.frame()
        result = r.move_to_view(guide, pose, self.generation, stamp, image)
        if not result or interrupted(result):
            return self.failed("未能执行来路短段，重新定位")
        r.await_stop()
        now = self.current()
        if not now or now.distance(p) > 0.4 or now.distance(self.origin) < 0.25:
            return self.failed("未到观察位或平移不足")
        if self.look_at and now.distance(self.look_at[0]) <= 0.4:
            self.stage("恢复目标观察方向")
            return self.face(self.look_at[1])
        self.stage("回看原任务方向")
        return self.face(self.origin.yaw)


@dataclass(frozen=True)
class RecoveryDecision:
    strategy: str
    baseline: float
    options: tuple
    attempt: int
    guide: object
    look_at: tuple | None
    hint: dict
    source: str
    degrees: int | None


def _observation(run, obs, pose, history_key, stamp, conflict, tried):
    """Choose a viewing sector independently of whether motion can be executed."""
    c, ex = run.c, run.executive
    generation = history_key[1]
    hint = run.map_hint(pose, generation) or {}
    # Positive yaw is left. Prefer the remembered target, otherwise
    # face away from the last close landmark. Only retrace measured travel.
    # An observation position alone has no preferred scan angle.
    if "bearing_deg" not in hint:
        hint = {}
    bearing = hint.get("bearing_deg") or 0
    if (
        not hint
        and not obs.get("target_visible")
        and not run.executive.landmark.last_ray
    ):
        remembered = run.candidates.direction(history_key, pose)
        if remembered is not None and abs(remembered) >= 10:
            hint = {"bearing_deg": remembered, "source": "candidate"}
            bearing = remembered
    if (
        not obs.get("target_visible")
        and not obs.get("arrival_edge")
        and not conflict
        and not hint.get("xy")
        and abs(bearing) < 10
        and not run.diagnostics.get("instance_conflict")
    ):
        angle = run.monitor.direction(history_key, stamp, pose)
        cue = (
            {"source": "recent_pixel", "bearing_deg": angle}
            if angle is not None and abs(angle) >= 10
            else None
            if ex.landmark.identity
            else run.survey_direction(pose, generation)
        )
        if cue and abs(cue["bearing_deg"]) >= 10:
            hint = cue
            bearing = cue["bearing_deg"]
            run.record("scan_prior", source=cue["source"], bearing_deg=bearing)
    if not hint and not conflict and not tried:
        cue = run.registered_view(pose, generation, obs)
        if cue and abs(cue["bearing_deg"]) >= 10:
            hint = cue
            bearing = cue["bearing_deg"]
    if (
        not hint
        and not conflict
        and not tried
        and not obs.get("target_visible")
        and not obs.get("arrival_edge")
        and not ex.landmark.identity
    ):
        opening = ex.branches.opening(
            pose,
            obs.get("branches"),
            lambda deg: run.recovery_history.unexamined(history_key, pose, deg),
        )
        if opening is not None:
            hint = {"source": "opening", "bearing_deg": opening}
            bearing = opening
    if (
        not hint
        and not conflict
        and not tried
        and not obs.get("target_visible")
        and not obs.get("arrival_edge")
        and c.scan
    ):
        sectors = c.scan.sectors(run.site, run.trail.id, pose)
        if sectors:
            front, left, right = sectors
            run.record("dense_sectors", front=front, left=left, right=right)
            if (left == "floor") != (right == "floor"):
                bearing = 35 if left == "floor" else -35
                hint = {"source": "dense_sector", "bearing_deg": bearing}
                run.record("scan_prior", **hint)
    branch = None
    if (
        ex.mode == "Explore"
        and not hint
        and not obs.get("target_visible")
        and not obs.get("arrival_edge")
    ):
        branch = ex.branches.next_yaw(pose)
        if branch is not None:
            bearing = math.degrees(math.remainder(branch - pose.yaw, math.tau))
    return hint, bearing, branch


def _departure_view(run, pose, history_key, hint, previous_ray, local, options):
    """Prefer looking away from a measured flank. A turn alone does not solve the leg."""
    ex, generation = run.executive, history_key[1]
    side = (-1 if run.exit_side == "left" else 1) if run.exit_side else (
        -1 if previous_ray >= 0 else 1
    )
    target = hint.get("bearing_deg") or 0
    # Near the optical axis the previous station's sign is unstable.
    # Use the new station solely to pick a stationary observation.
    if not run.exit_side and abs(previous_ray) < math.radians(5) and ex.landmark.last_ray and not local:
        origin, ray, epoch = ex.landmark.last_ray
        look = math.degrees(math.remainder(ray - pose.yaw, math.tau))
        if (
            epoch == generation
            and origin.distance(pose) <= 0.10
            and 10 <= abs(look) <= 35
            and abs(look - math.degrees(previous_ray)) > 10
            and (abs(target) < 10 or abs(target - look) <= 15)
        ):
            side = -1 if look < 0 else 1
            target = look
    strategy = "scan_right" if side < 0 else "scan_left"
    if strategy not in options:
        scans = [p for p, name in local if name == strategy]
        delta = (
            run.recovery_history.extend_scan(history_key, pose, strategy, scans[0])
            if len(scans) == 1
            else None
        )
        if not delta:
            # Reacquiring an already visible goal says nothing about getting
            # past the obstruction. Try an unseen sector relative to the first
            # scan's *origin*, not a turn straight back to the same image.
            prior = run.recovery_history.last_scan
            other = "scan_left" if side < 0 else "scan_right"
            if not prior or other not in options or not scans:
                return None
            attempt = prior.attempt
            origin = attempt.origin
            if (
                (attempt.key, attempt.strategy) != (history_key, strategy)
                or origin != scans[-1] or prior.pose.distance(pose) >= 0.45
                or (attempt.executed and not prior.visible)
            ):
                return None
            bearing = origin.yaw - side * math.radians(35)
            if not run.recovery_history.novel(history_key, pose, bearing):
                return None
            current = run.front_reading(run.clock.monotonic())
            if current and current.level != "open":
                return None
            run.record("recovery_switch", previous=strategy, strategy=other,
                       reason="已观察但离站仍无进展")
            return other, origin.yaw
        options.append(strategy)
        run.record("scan_extended", strategy=strategy, degrees=delta)
    else:
        delta = target if 10 <= target * side <= 35 else side * 20
    baseline = pose.yaw + math.radians(delta - side * 35)
    return strategy, baseline


def _rank_views(run, obs, pose, history_key, order, baseline, options, hint):
    """Experience and the semantic service can only reorder feasible camera looks."""
    changed = False
    if (
        not hint
        or hint.get("source") in ("survey_view", "local", "recent_pixel")
        and not hint.get("xy")
    ) and os.getenv("LIGHTRUA_RECOVERY", "1") != "0":
        priors, refs = {}, {}
        if os.getenv("LIGHTRUA_LEARNING", "1") != "0":
            priors, refs = experience.scores(
                run.c.db.db,
                run.site,
                run.trail.id,
                run.j.current["goal"],
                pose,
                baseline=baseline,
            )
        before = order
        order = run.recovery_history.rank(history_key, pose, baseline, order, priors)
        changed = order != before
        run.record(
            "recovery_rank",
            allowed=options,
            before=before,
            ranked=order,
            scores=priors,
            source_runs=refs,
        )
    if not hint and not changed:
        preferred = harness.prefer(order, options, obs.get("view_preference"))
        if preferred is not order and run.recovery_history.novel(
            history_key,
            pose,
            baseline + math.radians(35 if preferred[0] == "scan_left" else -35),
        ):
            run.record("recovery_preference", choice=preferred[0], allowed=options)
            order = preferred
    return order


def continuous_return(run, path, pose, generation, max_offset):
    """Check the entire recorded return path before starting its first leg."""
    return (
        run.trail.generation == generation
        and len(path) >= 2
        and path[0].pose.distance(pose) <= max_offset
        and all(a.pose.distance(b.pose) <= 1.45 for a, b in zip(path, path[1:]))
        and not run.c.db.spatial.closed(run.site, [m.node for m in path if m.node])
    )


def _restart_guide(run, pose, generation):
    entry = run.j.previous_place if run.j.index else run.j.start
    guide = run.trail.guide(entry) if entry else None
    if (
        guide
        and guide.path[-1].pose.distance(pose) >= 0.75
        and continuous_return(run, guide.path, pose, generation, 0.45)
    ):
        return guide
    run.record(
        "replan_exhausted", reason="没有连续的本段回退路线", goal=run.j.current["goal"]
    )


def choose_recovery(run, obs, stamp, pose, history_key, reason):
    """Rank allowed skills under the controller lock. No image waits or physical dispatch."""
    ex = run.executive
    generation = history_key[1]
    run.recovery_history.seen(history_key, pose)
    previous = [(p, name) for step, p, name in run.replans if step == run.j.index]
    restarted = any(name == "restart_leg" for _, name in previous)
    local = [(p, name) for p, name in previous if p.distance(pose) < 0.55]
    local_attempts = [name for _, name in local]
    tried = set(local_attempts)
    if "restart_leg" in tried:
        return None
    previous_ray = ex.exit_bearing(pose, generation)
    conflict = run.exit_conflict and (previous_ray is not None or bool(run.exit_side))
    best = run.window.observer(history_key)
    localized = guide = None
    if "retreat" not in tried and not obs.get("arrival_edge") and not conflict:
        if best and not obs.get("target_visible"):
            localized = viewpoint(run.trail.points, pose, best)
        guide = localized or retreat_edge(run.trail.points, pose)
        if guide and run.closed_return():
            localized = guide = None
    options = [
        name
        for name in ("scan_left", "scan_right", "retreat")
        if name not in tried and (name != "retreat" or guide)
    ]
    # A live flank warning calls for observation before any translation.
    run.record(
        "recovery_options",
        local_attempts=local_attempts,
        earlier_attempts=len(previous),
        allowed=options.copy(),
        position=vars(pose).copy(),
        restarted=restarted,
    )
    edge = obs.get("arrival_edge")
    # Exhaust distinct alternatives, not a count of attempts. A second edge
    # scan can leave a third strategy untried. A close cue excludes retracing.
    if not options and not conflict and not edge:
        if restarted:
            return None
        guide = _restart_guide(run, pose, generation)
        if not guide:
            return None
        strategy = run.tree.choose(
            run.j.index, recovery=["restart_leg"], allowed=["restart_leg"]
        )
        if strategy != "restart_leg":
            return None
        return RecoveryDecision(
            strategy,
            pose.yaw,
            (strategy,),
            len(previous) + 1,
            guide,
            None,
            {},
            strategy,
            None,
        )
    baseline = next((p.yaw for p, name in local if name.startswith("scan_")), pose.yaw)
    hint, bearing, branch = _observation(
        run, obs, pose, history_key, stamp, conflict, tried
    )
    if abs(bearing) < 10 and previous_ray is not None:
        bearing = -1 if previous_ray >= 0 else 1
    first = "scan_right" if bearing < 0 else "scan_left"
    second = "scan_left" if bearing < 0 else "scan_right"
    if edge in ("scan_left", "scan_right") and not conflict:
        if edge not in options:
            # This cue is relative to the new exposure. A second turn in the
            # same direction can expose an unseen sector, never flip its sign.
            sign = 1 if edge == "scan_left" else -1
            scans = [p for p, a in previous if a == edge and pose.distance(p) < 0.55]
            if (
                len(scans) != 1
                or sign * wrap(pose.yaw - scans[0].yaw) < math.radians(8)
                or not run.recovery_history.novel(
                    history_key, pose, pose.yaw + sign * math.radians(35)
                )
            ):
                return None
            options.append(edge)
            run.record("scan_extended", strategy=edge, degrees=sign * 35)
        baseline = pose.yaw
        first, second = (
            edge,
            "scan_left" if edge == "scan_right" else "scan_right",
        )
    order = [first, second, "retreat"]
    if (
        guide
        and not edge
        # Before leaving the station the arrival trail belongs to the
        # previous leg. Keep it as a fallback, not the first manoeuvre.
        and previous_ray is None
        and ("轨迹" in reason or "受阻" in reason)
        and ex.mode != "Explore"
    ):
        order = ["retreat", first, second]
    if localized and not edge and not conflict and "retreat" in options:
        order = ["retreat", first, second]
        run.record("recover_observation", observer=best, frame=localized.path[-1].id)
    if conflict:
        result = _departure_view(
            run, pose, history_key, hint, previous_ray or 0, local, options
        )
        if not result:
            return None
        strategy, baseline = result
        branch = None
        order = [strategy]
    elif edge:
        order = [edge]
    elif branch is None and not obs.get("target_visible") and order[0] != "retreat":
        order = _rank_views(run, obs, pose, history_key, order, baseline, options, hint)
    strategy = run.tree.choose(run.j.index, recovery=order, allowed=options)
    if not strategy:
        return None
    if (
        not edge
        and not conflict
        and hint.get("source") in ("registered_view", "candidate_pixel", "opening")
        and strategy == first
    ):
        turn = max(-40, min(40, bearing))
        baseline = pose.yaw + math.radians(turn - (35 if first == "scan_left" else -35))
        run.record("scan_prior", **hint)
    elif branch is not None and 12 <= abs(bearing) <= 80 and strategy == first:
        # Reuse the bounded turn skill, only changing the observation yaw.
        baseline = branch - math.radians(35 if first == "scan_left" else -35)
        run.record(
            "explore_view",
            degrees=round(bearing),
            remaining=ex.branches.remaining,
        )
    elif (
        not conflict
        and not edge
        and not tried
        and strategy == first
        and not obs.get("target_visible")
        and hint.get("xy")
        and hint.get("inliers", 0) >= 2
        and (
            hint.get("source") == "local"
            or (hint.get("source") == "aligned" and run.sfm_refs)
        )
        and 12 <= abs(bearing) <= 55
    ):
        # Centre the target in one observation. Keep the other side
        # independent if the first attempt fails without moving.
        baseline = pose.yaw + math.radians(
            bearing - (35 if first == "scan_left" else -35)
        )
        run.record("map_scan", degrees=bearing, inliers=hint["inliers"])

    source = strategy
    degrees = None
    if strategy.startswith("scan_"):
        degrees = round(
            math.degrees(
                wrap(
                    baseline
                    - pose.yaw
                    + math.radians(35 if strategy == "scan_left" else -35)
                )
            )
        )
        source = (
            "departure"
            if conflict
            else "edge"
            if edge
            else "coverage"
            if strategy != first
            else hint.get("source") or ("fork" if branch is not None else "coverage")
        )
    look = (
        run.window.look_at(history_key)
        if strategy == "retreat" and guide is localized and localized
        else None
    )
    return RecoveryDecision(
        strategy,
        baseline,
        tuple(options),
        len(previous) + 1,
        guide,
        look,
        hint,
        source,
        degrees,
    )
