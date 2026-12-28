"""Per-run RGB keyframes. Poses never cross an odometry session boundary."""

import io
import math
import uuid
from dataclasses import dataclass

from PIL import Image

from odometry import wrap


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    @classmethod
    def from_row(cls, row):
        return cls(row["x"], row["y"], row["yaw"])

    def distance(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)


def paired_pose(track, stamp):
    if not track.rows:
        return None
    row = min(track.rows, key=lambda r: abs(r["t"] - stamp))
    if abs(row["t"] - stamp) > 0.15:
        return None
    return Pose.from_row(row)


@dataclass(frozen=True)
class Mark:
    id: int
    pose: Pose
    node: int | None


class Trail:
    def __init__(self):
        self.id = uuid.uuid4().hex
        self.points = []
        self.generation = None
        self.guide_index = None
        self.active = None

    def bind(self, generation):
        if self.generation is not None and self.generation != generation:
            raise RuntimeError("里程参考系已改变，不能沿用旧航向")
        self.generation = generation

    def capture(self, db, site, pose, jpeg, event="sample", node=None):
        if self.points:
            last = self.points[-1]
            moved = last.pose.distance(pose)
            turned = abs(math.degrees(wrap(pose.yaw - last.pose.yaw)))
            if event in ("sample", "back") and moved < 0.85 and turned < 35:
                return
            if moved < 0.12 and turned < 8 and (node is None or node == last.node):
                return
        with Image.open(io.BytesIO(jpeg)) as im:
            im.draft("RGB", (320, 180))
            im.thumbnail((384, 256))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=78)
        key = db.add_frame(site, self.id, pose, event, node, buf.getvalue())
        self.points.append(Mark(key, pose, node))

    def rejoin(self, mark, pose):
        if not pose or mark not in self.points or mark.pose.distance(pose) > 0.8:
            raise RuntimeError("回退位置与路口不一致，已保留路线")
        del self.points[self.points.index(mark) + 1 :]
        self.active = None

    def guide(self, dest, first=False):
        indices = [i for i, p in enumerate(self.points) if p.node == dest]
        if not indices:
            return None
        index = indices[0] if first else indices[-1]
        return Guide(list(reversed(self.points[index:])))

    def select(self, j):
        if j.index != self.guide_index:
            self.guide_index = j.index
            dest = j.destination()
            self.active = self.guide(dest) if dest else None
            # A completed round trip is not part of the next trip. From
            # a verified start use the original forward leg, up to this goal.
            if (
                dest
                and j.current["kind"] == "revisit"
                and dest != j.start
                and self.points
                and self.points[-1].node == j.start
                and j.start
            ):
                for end in range(len(self.points) - 2, -1, -1):
                    if self.points[end].node != dest:
                        continue
                    start = next(
                        (
                            i
                            for i in range(end - 1, -1, -1)
                            if self.points[i].node == j.start
                        ),
                        None,
                    )
                    if start is not None:
                        self.active = Guide(self.points[start : end + 1], forward=True)
                        break
            if self.active:
                self.active.refine_goal = j.current["kind"] == "return"
        return self.active


class Guide:
    """Follow the recorded chain in order. Never jump to a nearby crossing."""

    def __init__(self, reverse, forward=False):
        self.refine_goal = True
        self.path = reverse
        self.forward = forward
        self.cursor = min(1, len(reverse) - 1)
        self.turns = 0
        self.alignment = None
        self.target = self.cursor

    def nodes(self):
        nodes = []
        for mark in self.path[self.cursor :]:
            if mark.node and (not nodes or mark.node != nodes[-1]):
                nodes.append(mark.node)
        return nodes

    def straight_sample(self, i):
        """A bypassable sample must lie inside a straight, unnamed leg."""
        if i <= 0 or i + 1 >= len(self.path) or self.path[i].node:
            return False
        a, b, c = (m.pose for m in self.path[i - 1 : i + 2])
        ab, bc = a.distance(b), b.distance(c)
        if min(ab, bc) < 0.2:  # co-located turn frames
            return False
        return (
            (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y)
        ) >= ab * bc * math.cos(math.radians(32))

    def passed(self, i, pose):
        if not self.straight_sample(i):
            return False
        a, b = self.path[i - 1].pose, self.path[i].pose
        ux, uy = (b.x - a.x) / a.distance(b), (b.y - a.y) / a.distance(b)
        x, y = pose.x - b.x, pose.y - b.y
        # Project onto the current edge only. Do not pick a global nearest point.
        return 0 <= ux * x + uy * y <= 1.25 and abs(ux * y - uy * x) <= 0.8

    def reconnect(self, pose):
        """Suggest a local projection after an overshoot. Never cross an anchor."""
        if self.cursor == 0 or self.cursor >= len(self.path) - 1:
            return None
        base = self.path[self.cursor - 1].pose
        start = self.path[self.cursor].pose
        if pose.distance(start) <= 1.25:
            return None
        original = math.atan2(start.y - base.y, start.x - base.x)
        for i in range(self.cursor, min(self.cursor + 4, len(self.path) - 1)):
            if not self.straight_sample(i):
                return None
            a, b = self.path[i].pose, self.path[i + 1].pose
            yaw = math.atan2(b.y - a.y, b.x - a.x)
            if abs(wrap(yaw - original)) > math.radians(25) or abs(
                wrap(yaw - pose.yaw)
            ) > math.radians(35):
                return None
            dx, dy = pose.x - a.x, pose.y - a.y
            along = dx * math.cos(yaw) + dy * math.sin(yaw)
            lateral = dy * math.cos(yaw) - dx * math.sin(yaw)
            if 0 <= along < a.distance(b) and abs(lateral) <= 0.65:
                return i + 1
        return None

    def final_leg(self):
        """Independent terminal check, bounded by the remaining route, not a chord."""
        remaining = 0.0
        for i in range(self.cursor, len(self.path) - 1):
            remaining += self.path[i].pose.distance(self.path[i + 1].pose)
            if remaining > 2.6 or not self.straight_sample(i):
                return False
        return True

    def lookahead(self, pose, lead=1.1):
        """Project onto the current segment and walk the polyline up to the target."""
        a = self.path[max(0, self.cursor - 1)].pose
        for i in range(self.cursor, self.target + 1):
            b = self.path[i].pose
            length = a.distance(b)
            if length > 0.01:
                ux, uy = (b.x - a.x) / length, (b.y - a.y) / length
                if i == self.cursor:
                    lead += min(
                        length, max(0.0, (pose.x - a.x) * ux + (pose.y - a.y) * uy)
                    )
                if lead <= length:
                    return Pose(a.x + lead * ux, a.y + lead * uy, b.yaw)
                lead -= length
            a = b
        return a

    def on_current_edge(self, pose):
        """Only the active measured segment, never a nearby parallel corridor."""
        if self.cursor == 0:
            return False
        a, b = self.path[self.cursor - 1].pose, self.path[self.cursor].pose
        dx, dy = b.x - a.x, b.y - a.y
        length2 = dx * dx + dy * dy
        if length2 < 0.01:
            return False
        fraction = max(0, min(1, ((pose.x - a.x) * dx + (pose.y - a.y) * dy) / length2))
        return (
            math.hypot(pose.x - a.x - fraction * dx, pose.y - a.y - fraction * dy)
            <= 0.65
        )

    def hint(self, pose):
        path = self.path
        last = len(path) - 1
        self.reached(pose)
        while self.cursor < last and (
            pose.distance(path[self.cursor].pose) <= 0.65
            or self.passed(self.cursor, pose)
        ):
            self.cursor += 1
            self.turns = 0
        # Look ahead on a straight leg, never through a bend or a named place.
        i = self.cursor
        while i < last and self.straight_sample(i):
            p, q = path[i].pose, path[i + 1].pose
            if pose.distance(q) > 2.6:
                break
            if abs(
                wrap(
                    math.atan2(q.y - p.y, q.x - p.x)
                    - math.atan2(p.y - pose.y, p.x - pose.x)
                )
            ) > math.radians(32):
                break
            i += 1
        self.target = i
        return self.target_hint(pose)

    def terminal_near(self, pose):
        end = self.path[-1].pose
        d = pose.distance(end)
        if not self.refine_goal:
            return d <= 0.8
        if d <= 0.40 or len(self.path) < 2:
            return d <= 0.40
        # Keep the old catch window beyond the goal plane. Never send a
        # missed goal around for another lap to improve the stopping error.
        a = self.path[-2].pose
        return (
            d <= 0.8
            and (pose.x - end.x) * (end.x - a.x) + (pose.y - end.y) * (end.y - a.y) >= 0
        )

    def needs_alignment(self, pose):
        end = self.path[-1].pose
        d = pose.distance(end)
        ahead = (end.x - pose.x) * math.cos(pose.yaw) + (end.y - pose.y) * math.sin(
            pose.yaw
        )
        return d <= 0.8 and ahead < math.cos(math.radians(35)) * d

    def target_hint(self, pose):
        path = self.path
        last = len(path) - 1
        i = self.target
        target = path[i]
        p = target.pose
        distance = pose.distance(p)
        near = i == last and self.terminal_near(pose)
        heading = p.yaw if near else math.atan2(p.y - pose.y, p.x - pose.x)
        angle = round(math.degrees(wrap(heading - pose.yaw)))
        return dict(
            direction="forward" if self.forward else "reverse",
            frame=target.id,
            goal_distance_m=round(pose.distance(path[-1].pose), 2),
            next_place=target.node,
            distance_m=round(distance, 2),
            turn_deg=angle,
            near=near,
            frames_left=last - i,
            view_delta_deg=round(math.degrees(wrap(p.yaw - pose.yaw))),
        )

    def roll_dense(self, pose, previous):
        """Roll over clustered anonymous samples. Never skip a corner or a place."""
        if self.cursor not in (previous, previous + 1) or self.terminal_near(pose):
            return False
        i = previous
        if pose.distance(self.path[i].pose) > 0.55:
            return False
        while i + 1 < len(self.path) - 1 and i < previous + 6:
            if self.path[i].node is not None:
                return False
            ahead = self.path[i + 1].pose
            if self.path[i].pose.distance(ahead) > 1.35:
                return False
            i += 1
            if pose.distance(ahead) <= 0.65:
                continue
            length = pose.distance(ahead)
            if length > 1.8:
                return False
            dx, dy = ahead.x - pose.x, ahead.y - pose.y
            if abs(wrap(math.atan2(dy, dx) - pose.yaw)) > math.radians(25):
                return False
            # Each intermediate waypoint must be on the short chord, in order.
            prev = 0.0
            for mark in self.path[previous:i]:
                u, v = mark.pose.x - pose.x, mark.pose.y - pose.y
                dot = u * dx + v * dy
                if not prev - 0.08 * length <= dot <= length * length or abs(
                    u * dy - v * dx
                ) > 0.15 * pose.distance(ahead):
                    return False
                prev = max(prev, dot)
            self.target = self.cursor = i
            self.turns = 0
            return True
        return False

    def continue_edge(self, pose, previous):
        """Advance only one anonymous sample along a measured forward leg."""
        if not self.straight_sample(previous) or self.cursor not in (
            previous,
            previous + 1,
        ):
            return False
        if self.cursor == len(self.path) - 1 or self.terminal_near(pose):
            return False
        here = self.path[previous].pose
        ahead = self.path[previous + 1].pose
        if (
            pose.distance(here) > 0.55
            or pose.distance(ahead) <= 0.65
            or here.distance(ahead) > 2.6
        ):
            return False
        heading = math.atan2(ahead.y - pose.y, ahead.x - pose.x)
        if abs(wrap(heading - pose.yaw)) > math.radians(25):
            return False
        self.cursor = self.target = previous + 1
        self.turns = 0
        return True

    def reached(self, pose):
        while self.cursor < self.target and (
            pose.distance(self.path[self.cursor].pose) <= 0.65
            or self.passed(self.cursor, pose)
        ):
            self.cursor += 1
            self.turns = 0
        if (
            self.terminal_near(pose) or self.needs_alignment(pose)
        ) and self.final_leg():
            self.cursor = self.target = len(self.path) - 1
            return True
        if self.cursor == self.target and self.passed(self.target, pose):
            self.cursor += 1
            self.target = self.cursor
            self.turns = 0
            return True
        if self.target == len(self.path) - 1:
            return False
        if pose.distance(self.path[self.target].pose) <= 0.55:
            self.cursor = self.target
            return True
        return False


class HomeGuide(Guide):
    """An odometric goal for LightNav. The bearing is not a traversable edge."""

    def __init__(self, departure, home):
        super().__init__([departure, home])
        self.last_instruction = departure.pose
        self.best = departure.pose.distance(home.pose)
        self.last_progress = departure.pose
        self.replan = False

    def hint(self, pose):
        return dict(self.target_hint(pose), direction="home")

    def on_current_edge(self, pose):
        # A detour changes the bearing. There is no outbound strip to stay on.
        return True

    def lookahead(self, pose, lead=1.1):
        end = self.path[-1].pose
        d = pose.distance(end)
        k = min(1.0, lead / d) if d else 1.0
        return Pose(
            pose.x + k * (end.x - pose.x), pose.y + k * (end.y - pose.y), end.yaw
        )

    def refresh(self, pose):
        """Update egocentric text only after material motion on this HOME leg."""
        if self.replan or self.reached(pose):
            return
        hint = self.hint(pose)
        prev = self.hint(self.last_instruction)
        if abs(hint["turn_deg"]) >= 70:
            return
        if (
            abs(hint["distance_m"] - prev["distance_m"]) >= 0.85
            or abs(hint["turn_deg"] - prev["turn_deg"]) >= 15
            or (abs(hint["turn_deg"]) >= 35) != (abs(prev["turn_deg"]) >= 35)
        ):
            self.last_instruction = pose
            return dict(hint, moving=True)

    def travel(self, pose):
        """Leave room for a local detour, detect sustained loss of progress."""
        d = pose.distance(self.path[-1].pose)
        if d < self.best - 0.15:
            self.best = d
            self.last_progress = pose
        drift = self.last_progress.distance(pose)
        # After a real gain, do not continue on stale forward text when
        # the destination has swung out of view and progress has stopped.
        off_axis = (
            drift >= 0.45
            and self.path[0].pose.distance(self.path[-1].pose) - self.best >= 1
            and abs(self.hint(pose)["turn_deg"]) >= 70
        )
        self.replan = d > self.best + 0.8 or drift > 2.0 or off_axis
        return self.replan


class ViewpointGuide(Guide):
    """One short, contiguous observed edge. Never count it as goal arrival."""

    def reached(self, pose):
        start, end = (mark.pose for mark in self.path)
        # Stop and re-observe if the robot leaves this short edge.
        length = start.distance(end)
        dx, dy = pose.x - start.x, pose.y - start.y
        ux, uy = (end.x - start.x) / length, (end.y - start.y) / length
        along = ux * dx + uy * dy
        return (
            pose.distance(end) <= 0.30
            or along >= length
            or along < -0.15
            or abs(ux * dy - uy * dx) > 0.30
            or abs(wrap(pose.yaw - math.atan2(uy, ux))) > math.radians(45)
        )


def viewpoint(points, pose, observer):
    """Take only the next backtrack sample toward the last sighting, no chords."""
    if not points or pose.distance(points[-1].pose) > 0.35:
        return
    end = Pose(*observer, 0)
    if pose.distance(end) < 0.75:
        return
    seen = next(
        (i for i in reversed(range(len(points))) if points[i].pose.distance(end) < 0.4),
        None,
    )
    if seen is None:
        return
    origin = Mark(points[-1].id, pose, None)
    for mark in reversed(points[seen:-1]):
        distance = pose.distance(mark.pose)
        if distance > 1.4:
            return
        if distance >= 0.55:
            return ViewpointGuide([origin, mark])
        if mark.node and mark.node != points[-1].node:
            return
