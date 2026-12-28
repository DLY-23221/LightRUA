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
    resumed: bool = False

    def add(self, yaw):
        if all(
            abs(wrap(yaw - other)) > math.radians(22)
            for other in self.open + self.tried
        ):
            self.open.append(yaw)


def scan_candidate(candidates, pixel, available):
    """A weak observation may orient the camera. It never determines a path."""
    offset = (
        0.1 * (500 - pixel) if type(pixel) in (int, float) and 0 < pixel < 1000 else 0
    )
    pixel_cue = abs(offset) >= 10
    for candidate in candidates:
        yaw = candidate["bearing_deg"]
        if pixel_cue:
            if abs(offset - yaw) > 25 or offset * yaw <= 0:
                continue
            yaw = round((offset + yaw) / 2, 2)
        if abs(yaw) >= 10 and available(yaw):
            return dict(candidate, bearing_deg=yaw, pixel_support=pixel_cue)
    if pixel_cue and available(offset):
        return dict(source="candidate_pixel", bearing_deg=round(offset, 2))
    return None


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

    def rejoin(self, marks):
        """Rearm departure tracking even if the next view shows no openings."""
        self.forks = [f for f in self.forks if f.mark in marks]
        for fork in self.forks:
            fork.resumed = fork.mark == self.returning
            if fork.resumed:
                fork.departed = False
        self.returning = None

    def resume_angle(self, pose):
        fork = self.nearby(pose)
        if not fork or not fork.resumed:
            return None
        yaw = self.next_yaw(pose)
        if yaw is not None:
            return round(math.degrees(wrap(yaw - pose.yaw)), 2)

    def advance(self, pose):
        for fork in self.forks:
            p = fork.mark.pose
            if fork.departed or p.distance(pose) < 0.85:
                continue
            fork.departed = True
            fork.resumed = False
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

    def opening(self, pose, xs, available):
        """Use the present observation before committing a departure to fork memory."""
        options = []
        for x in xs or ():
            if type(x) not in (float, int) or not 0 < x < 1000:
                continue
            degrees = round((500 - x) * 0.1, 2)
            if (
                12 <= abs(degrees) <= 45
                and not self.repeated(pose, x)
                and available(degrees)
            ):
                options.append(degrees)
        return min(options, key=abs, default=None)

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
