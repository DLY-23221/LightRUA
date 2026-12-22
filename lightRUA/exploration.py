"""Mission-local fork memory. Only measured departures consume a direction."""

import math
from dataclasses import dataclass, field

from odometry import wrap
from trail import Mark


def bearing(pose, x):
    return wrap(pose.yaw + math.radians(0.1 * (500 - x)))


@dataclass
class Fork:
    mark: Mark
    open: list = field(default_factory=list)
    tried: list = field(default_factory=list)
    departed: bool = False

    def add(self, yaw):
        if all(
            abs(wrap(yaw - other)) > math.radians(22)
            for other in self.open + self.tried
        ):
            self.open.append(yaw)


class BranchBook:
    def __init__(self):
        self.forks = []
        self.returning = None
        self.recoveries = 0

    @property
    def remaining(self):
        return sum(len(f.open) for f in self.forks)

    def nearby(self, pose):
        return next(
            (f for f in reversed(self.forks) if f.mark.pose.distance(pose) <= 0.75),
            None,
        )

    def observe(self, mark, xs, pose=None):
        pose = pose or mark.pose
        fork = self.nearby(pose)
        if not fork:
            fork = Fork(mark)
            self.forks.append(fork)
        fork.departed = False
        for x in xs:
            fork.add(bearing(pose, x))

    def advance(self, pose):
        for fork in self.forks:
            p = fork.mark.pose
            if fork.departed or p.distance(pose) < 0.85:
                continue
            fork.departed = True
            yaw = math.atan2(pose.y - p.y, pose.x - p.x)
            if fork.open:
                nearest = min(fork.open, key=lambda angle: abs(wrap(yaw - angle)))
                if abs(wrap(nearest - yaw)) <= math.radians(35):
                    fork.open.remove(nearest)
                    yaw = nearest
            fork.tried.append(yaw)

    def repeated(self, pose, x):
        fork = self.nearby(pose)
        return bool(
            fork
            and any(
                abs(wrap(bearing(pose, x) - a)) < math.radians(20) for a in fork.tried
            )
        )

    def next_yaw(self, pose):
        """Prefer an unvisited bearing separated from recorded departures."""
        fork = self.nearby(pose)
        if not fork:
            return None

        def separation(yaw):
            return min((abs(wrap(yaw - t)) for t in fork.tried), default=math.pi)

        candidates = [yaw for yaw in fork.open if separation(yaw) > math.radians(20)]
        return max(
            candidates,
            key=lambda yaw: (separation(yaw), -abs(wrap(yaw - pose.yaw))),
            default=None,
        )

    def context(self, pose):
        fork = self.nearby(pose)
        if not fork:
            return {}

        def relative(angles):
            return [round(math.degrees(wrap(a - pose.yaw))) for a in angles]

        return dict(
            unvisited_deg=relative(fork.open), explored_deg=relative(fork.tried)
        )

    def fallback(self, marks, pose):
        ids = {m.id for m in marks}
        return next(
            (
                f.mark
                for f in reversed(self.forks)
                if f.mark.id in ids and f.open and f.mark.pose.distance(pose) > 0.9
            ),
            None,
        )
