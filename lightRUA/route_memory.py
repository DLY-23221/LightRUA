"""Geometric hints from verified autonomous arrivals."""

import math
import re
from dataclasses import dataclass

import numpy as np

from atlas import goal_key
from exploration import bearing
from odometry import wrap
from trail import Pose


def key(name):
    return goal_key(re.sub(r"^(?:走向|去往)", "", name.strip()))


def turn_fixes(old, current, a, b):
    """One adjacent pivot, never chained. These hints cannot add traversable cells."""
    common = old.keys() & current.keys()
    if not common or a.distance(b) > 0.15 or abs(wrap(a.yaw - b.yaw)) < math.radians(5):
        return current
    for k in common:
        f, g = old[k], current[k]
        if math.hypot(f.x - g.x, f.y - g.y) > 0.20 or abs(
            wrap(f.yaw - g.yaw)
        ) > math.radians(3):
            return current
    return old | current


@dataclass
class Approach:
    """A stopped viewpoint, not an obstacle, target centre or arrival proof."""

    xy: tuple
    origin: Pose
    best: float = math.inf
    away: Pose | None = None
    close: bool = False
    review_only: bool = False
    final_budget: float | None = None

    def distance(self, pose):
        return math.dist(self.xy, (pose.x, pose.y))

    def angle(self, pose):
        x, y = self.xy
        return wrap(math.atan2(y - pose.y, x - pose.x) - pose.yaw)

    def update(self, pose):
        d = self.distance(pose)
        self.best = min(self.best, d)
        if self.final_budget is not None:
            # Count sideways motion too. The object may leave the camera before
            # range decreases. Only latch a brake, never assert arrival.
            self.close = self.origin.distance(pose) >= self.final_budget or d <= 0.5
            return self.close
        if (
            self.origin.distance(pose) < 1
            or self.distance(self.origin) - self.best < 0.7
        ):
            return False
        missed = self.best < 2.5 and d > self.best + 0.4
        # Allow for inference and braking travel before the old observation
        # point. This is not a measurement of distance to the physical object.
        if d <= 1.35 or missed:
            self.close = True
            return True
        # A single head swing or rotating in place cannot trip this check.
        if d > 4 or abs(self.angle(pose)) < math.radians(48):
            self.away = None
            return False
        self.away = self.away or pose
        return self.away.distance(pose) >= 0.3


class GoalEstimate:
    """A triangulated target can schedule a look, never prove clearance or arrival."""

    def __init__(self):
        self.context = self.xy = self.tentative = None

    def progress(self, context):
        # Two intersecting rays may rank a view but cannot steer or certify arrival.
        if self.context == context:
            return self.xy or self.tentative

    def observe(self, context, hint):
        if context != self.context:
            self.context, self.xy, self.tentative = context, None, None
        if not hint or not hint.get("xy"):
            return
        xy = tuple(hint["xy"])
        old = self.progress(context)
        if old and math.dist(xy, old) > 0.8:
            self.xy = self.tentative = None
            return
        if hint.get("inliers", 0) >= 3:
            self.xy = xy
        elif hint.get("inliers") == 2:
            self.tentative = xy

    def disagrees(self, context, pose, obs):
        """After STOP a distant detection cannot silently replace a nearby landmark."""
        if (
            context != self.context
            or not self.xy
            or not pose
            or obs.get("action") != "navigate"
            or not obs.get("target_visible")
            or obs.get("proximity") != "distant"
            or not obs.get("target_x")
        ):
            return False
        goal = Approach(self.xy, pose)
        delta = wrap(goal.angle(pose) + pose.yaw - bearing(pose, obs["target_x"]))
        return goal.distance(pose) <= 1.4 and abs(delta) > math.radians(35)

    def final_watch(self, context, pose, obs):
        """A new segment after a map review must not lose its terminal guard."""
        if (
            self.context != context
            or not self.xy
            or obs.get("action") != "navigate"
            or not obs.get("target_consistent")
            or not obs.get("target_visible")
        ):
            return
        x, base, box = obs.get("target_x"), obs.get("base_y"), obs.get("target_box")
        if not (
            isinstance(x, (float, int))
            and 0 < x < 1000
            and isinstance(base, (float, int))
            and 600 <= base <= 1000
            and isinstance(box, (tuple, list))
            and len(box) == 4
            and all(isinstance(v, (int, float)) for v in box)
            and box[0] <= x <= box[2]
            and abs(base - box[3]) <= 60
            and box[3] - box[1] >= 60
        ):
            return
        watch = Approach(self.xy, pose, review_only=True)
        distance = watch.distance(pose)
        if distance > 1.65 or (
            distance > 0.4
            and abs(wrap(watch.angle(pose) + pose.yaw - bearing(pose, x)))
            > math.radians(15)
        ):
            return
        # Remaining displacement to a stopped observation, not a drive request.
        # Avoid carrying an off-axis target into the blind part of the image.
        watch.final_budget = max(
            0.0, min(0.25 if abs(x - 500) >= 150 else 0.65, distance - 0.55)
        )
        return watch

    def watch(self, context, pose, image_x):
        if (
            self.context != context
            or not self.xy
            or type(image_x) not in (int, float)
            or not 0 < image_x <= 1000
        ):
            return
        watch = Approach(self.xy, pose, review_only=True)
        error = wrap(watch.angle(pose) + pose.yaw - bearing(pose, image_x))
        if 2 <= watch.distance(pose) <= 14 and abs(error) < math.radians(15):
            return watch


def approach(db, site, goal, pose, image_x, registrations):
    """Require distinct directly localized trips and agreement with this view."""
    if (
        len(registrations) < 2
        or type(image_x) not in (int, float)
        or not 0 <= image_x <= 1000
    ):
        return
    # Read-only replay can also open databases from before review support.
    rejected = set()
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='rejected_visits'"
    ).fetchone():
        rejected = set(
            db.execute("SELECT run,step FROM rejected_visits WHERE site=?", (site,))
        )
    excluded = set()
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='navigation_exclusions'"
    ).fetchone():
        excluded = {
            r
            for (r,) in db.execute(
                "select run from navigation_exclusions where site=?", (site,)
            )
        }
    centers = []
    for ref, t in registrations.items():
        if ref in excluded:
            continue
        rows = db.execute(
            """select distinct f.id,f.x,f.y,json_extract(e.data,'$.goal'),json_extract(e.data,'$.step')
            from route_frames f join run_events e on f.run=e.run and f.site=e.site
            and f.node=json_extract(e.data,'$.node')
            where f.site=? and f.run=? and f.event='place' and json_valid(e.data) and json_extract(e.data,'$.kind')='verified'""",
            (site, ref),
        )
        places = [
            t.point(x, y)
            for _, x, y, name, step in rows
            if (ref, step) not in rejected
            and isinstance(name, str)
            and key(name) == key(goal)
        ]
        if len(places) > 1:
            return
        centers.extend(places)
    if len(centers) < 2 or any(
        math.dist(p, q) > 1.15 for p in centers for q in centers
    ):
        return
    watch = Approach(tuple(map(float, np.mean(centers, axis=0))), pose)
    if 2 <= watch.distance(pose) <= 14 and abs(
        wrap(watch.angle(pose) + pose.yaw - bearing(pose, image_x))
    ) < math.radians(20):
        return watch
