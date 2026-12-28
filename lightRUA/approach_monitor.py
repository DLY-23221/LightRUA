"""Frame-level landmark tracking. Return observations, never command motion."""

import math
from copy import deepcopy
from typing import NamedTuple

import harness
import instance
import route_memory


class Target(NamedTuple):
    step: int
    generation: int
    goal: str

    def defer(self, image, obs):
        # The same image object is checked by the segment opener. Retain
        # the coordinates it described even if the caller edits the response.
        return self.step, self.generation, image, deepcopy(obs)

    def watch(self, db, site, pose, obs, maps, estimate, *, checked, identity):
        if not checked:
            x = obs.get("target_x")
            return route_memory.approach(
                db, site, self.goal, pose, x, maps
            ) or estimate.watch(self, pose, x)
        if identity:
            return estimate.final_watch(self, pose, obs)

    def start(self, pose, obs, image, *, allow_edge):
        seed = growth = edge = None
        if obs.get("target_x") and obs.get("base_y"):
            seed = instance.TrackSeed(
                self[:2], pose, obs["target_x"], obs["base_y"], self.goal
            )
        box = instance.BoxFlow.start(image, obs)
        if seed:
            growth = seed.acquire(self[:2], pose, image)
        if (
            not growth
            and not box
            and allow_edge
            and not obs.get("base_y")
            and obs.get("proximity") == "distant"
        ):
            edge = instance.EdgeWatch.start(image, obs.get("target_x"), pose)
        return Tracks(seed, growth, box, edge, pose if growth or box else None)


class Tracks(NamedTuple):
    seed: instance.TrackSeed | None
    growth: instance.Growth | None
    box: instance.BoxFlow | None
    edge: instance.EdgeWatch | None
    origin: object | None

    def describe(self, pose, record):
        if self.box:
            record("box_watch", box=self.box.box.tolist())
        if self.growth:
            record("growth_watch", seed=self.growth.seed, origin=vars(pose))
        elif self.edge:
            record("edge_watch", seed=self.edge.seed, origin=vars(pose))


def eligible(obs):
    return (
        obs.get("target_visible")
        and obs.get("target_consistent")
        and not obs.get("instruction", "")
        .lower()
        .startswith(("walk through ", "walk into ", "walk along "))
    )


class Cue(NamedTuple):
    """A steering hint, an observation boundary or a lost target bearing."""

    aim: float | None = None
    source: str | None = None
    lost: tuple | None = None


class Exposure(NamedTuple):
    step: int
    generation: int
    stamp: float
    jpeg: bytes
    frames: tuple

    def pose(self):
        if self.frames and self.frames[-1][:3] == self[:3]:
            return self.frames[-1][3]

    def reacquire(self, seed, growth, box):
        if not seed or (growth and not growth.lost) or (box and not box.lost):
            return
        pose = self.pose()
        if pose:
            if growth:
                seed.tint = growth.seed[3]
            return seed.acquire(self[:2], pose, self.jpeg)

    def shift(self, tracker):
        return instance.turn_shift(
            self.frames, self.step, self.generation, tracker.stamp, self.stamp
        )

    def update(self, growth, box, origin, watch, *, sent, checked, record):
        """Update optical trackers outside the live lock, once per exposure."""
        hit = False
        aim = source = None
        if growth and not growth.lost:
            hit = growth.update(self.stamp, self.jpeg, shift=self.shift(growth))
            growth.pair_pose(self.stamp, self.pose())
            if growth.lost:
                record(
                    "growth_lost",
                    stamp=self.stamp,
                    component=growth.last,
                    frames=growth.count,
                )
                if sent and not watch and not checked and (not box or box.lost):
                    hint = growth.lost_bearing(
                        self.frames, self.step, self.generation, self.stamp, origin
                    )
                    if hint:
                        return Cue(lost=hint)
        if box:
            tracking = not box.lost
            shift = self.shift(box)
            center = box.update(self.stamp, self.jpeg, shift=shift)
            if tracking and box.lost:
                record(
                    "box_lost",
                    stamp=self.stamp,
                    box=box.box.tolist(),
                    frames=box.count,
                    shift=shift,
                )
            if center is not None:
                if box.count >= 3:
                    aim = center
                if box.near:
                    source = "box_flow"
            elif box.review_on_loss:
                source = "box_loss"
        elif growth and not growth.lost and growth.strong and growth.count >= 3:
            aim = growth.last[0]
        if sent and hit:
            source = harness.approach_boundary(growth, box, watch)
        return Cue(aim, source if sent else None)


def log_expansion(stamp, source, growth, box, record):
    if source in ("box_flow", "box_loss"):
        record("box_expansion", stamp=stamp, box=box.box.tolist(), source=source)
    else:
        record(
            "goal_expansion",
            stamp=stamp,
            seed=growth.seed,
            component=growth.last,
            edge=growth.edge,
            rapid_expansion=growth.rapid_expansion,
            frames=growth.count,
        )


def review_turn(owner, pose, edge, watch, still, record):
    """Use only the paired stop pose. The caller owns execution and authorization."""
    if edge:
        index, generation, last, ray = edge
        if (
            owner != (index, generation)
            or last.distance(pose) > 0.35
            or abs(math.remainder(last.yaw - pose.yaw, math.tau)) > math.radians(15)
            # The live reader runs synchronously under the caller's lock, only
            # for a still-valid bearing. Replay can pass a recorded boolean.
            or not (still() if callable(still) else still)
        ):
            return
        angle = round(math.degrees(math.remainder(ray - pose.yaw, math.tau)))
        turn = 10 <= abs(angle) <= 35
        record("edge_view", pose=vars(pose), degrees=angle, turn=turn)
    elif watch:
        angle = round(math.degrees(watch.angle(pose)))
        turn = watch.distance(pose) > 1 and 25 <= abs(angle) <= 110
        record("approach_review", xy=watch.xy, pose=vars(pose), degrees=angle)
    else:
        return
    return angle if turn else 0
