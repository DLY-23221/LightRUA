"""A bounded, odometry-tracked path between two LightNav predictions.

The model frame is always dated at capture. Only an already executing forward
arc can be tracked using newer telemetry. Neither the model nor the tracker
can revive a command whose motor or front sensor deadline has elapsed.
"""

from dataclasses import dataclass
import math

import near_field
import odometry
from course import ContinuousCourse, gradual_arc
from trail import Pose


@dataclass(frozen=True)
class TrackingPath:
    owner: str
    motor: object
    sensor: near_field.Monitor
    sequence: int
    generation: int
    journey: object
    step: int
    guide: object
    origin: Pose
    frame: float
    horizon: float
    waypoints: list

    @classmethod
    def capture(cls, r, plan):
        c, course = r.c, plan["course"]
        pred, origin = plan["pred"], plan["origin"]
        sensor, sample = c.camera.proximity, r.last_motion_sample
        path = pred.get("waypoints")
        if (
            not isinstance(course, ContinuousCourse)
            or not course.refresh
            or course.path is not path
            or not path
            or not gradual_arc(path)
            or pred["stop"]
            or not r.j
            or r.j.done
            or not r.last_twist
            or r.last_twist[0] <= 0
            or r.j.current["kind"] not in ("go", "return", "revisit")
            or not (r.watch_visual or r.watch_guide)
            or r.short_forward()
            or not origin
            or not isinstance(sensor, near_field.Monitor)
            or not sample
            or sample.level != "open"
            or not sample.sequence
            or c.feedback.track.generation != r.trail.generation
        ):
            return None
        # A LightNav waypoint represents 100 ms. Bound even a long, smooth
        # geometric path by BOTH its original horizon and the issued lease.
        horizon = min(plan["expiry"], plan["stamp"] + 0.1 * len(path))
        return cls(
            c.owner,
            c.motor,
            sensor,
            sample.sequence,
            c.feedback.track.generation,
            r.j,
            r.j.index,
            r.watch_guide,
            origin,
            plan["stamp"],
            horizon,
            path,
        )

    def current(self, r, now):
        c, track = r.c, r.c.feedback.track
        if (
            c.owner != self.owner
            or c.motor is not self.motor
            or not c.motor
            or not c.motor.moving
            or c.camera.proximity is not self.sensor
            or track.generation != self.generation
            or not track.rows
            or r.trail.generation != self.generation
            or r.j is not self.journey
            or r.j.index != self.step
            or r.watch_guide is not self.guide
            or not r.plan
            or r.plan.get("tracking") is not self
            or not r.last_twist
            or r.last_twist[0] <= 0
            or not now < min(self.horizon, r.motion_until)
            or c.feedback.expected_stop is not None
            or r.plan["veto"] is not None
            and r.plan["veto"].is_set()
        ):
            return False
        row = track.rows[-1]
        if not 0 <= now - row["t"] < odometry.MAX_AGE:
            return False
        # Reproject current motion onto the observed near half of the path.
        # Tracking ends at its last supported waypoint or after a deviation.
        dx, dy = row["x"] - self.origin.x, row["y"] - self.origin.y
        co, si = math.cos(self.origin.yaw), math.sin(self.origin.yaw)
        along, cross = dx * co + dy * si, dy * co - dx * si
        prev_x = prev_y = prev_yaw = 0.0
        for x, y, yaw in self.waypoints[:5]:
            if x > max(0.0, along):
                k = (max(0.0, along) - prev_x) / (x - prev_x)
                error = cross - (prev_y + k * (y - prev_y))
                heading = self.origin.yaw + prev_yaw + k * odometry.wrap(yaw - prev_yaw)
                return (
                    along >= -0.05
                    and abs(error) < 0.15
                    and abs(odometry.wrap(row["yaw"] - heading)) < math.radians(35)
                )
            prev_x, prev_y, prev_yaw = x, y, yaw
        return False

    def live(self, r, now):
        if not self.current(r, now):
            return False
        with self.sensor.condition:
            return (
                self.sensor.latest.sequence > self.sequence
                and self.sensor.open_through(self.sequence, now) is not None
            )
