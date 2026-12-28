"""Per-task navigation state. No hardware access or cloud decisions here."""

import math
import re
from collections import Counter, deque

from exploration import BranchBook, bearing
from odometry import wrap

# A bearing consistency tolerance for a just-visited near landmark.
# This is not a metric clearance estimate.
EXIT_MARGIN = math.radians(10)


def departure_overlap(old, speed, duration):
    vx, vy, rate = speed
    if not (vx or vy):
        return False
    sweep = rate * duration

    # Check the heading swept by a forward-moving body as well as the
    # velocity vector. A small lateral component does not clear the nose.
    def crosses(direction):
        diff = wrap(old - direction - sweep / 2)
        return abs(diff) <= abs(sweep) / 2 + EXIT_MARGIN

    return (vx > 0 and crosses(0)) or crosses(math.atan2(vy, vx))


def departure_twist(speed):
    """Remove sub-centimetre drift from an intentional pivot, preserving yaw."""
    vx, vy, rate = speed
    if math.hypot(vx, vy) < 0.025 and abs(rate) > 0.08:
        return [0.0, 0.0, rate]
    return speed


def disputed_side(obs, proof):
    """Only absence vs an explicitly separated side is eligible for a fresh check."""
    if not (
        obs.get("clear_leg") and obs.get("target_visible") and proof.get("visible")
    ):
        return None
    for side, other in ((obs, proof), (proof, obs)):
        if (
            side.get("ramp_path") in ("ramp_on_left", "ramp_on_right")
            and side.get("near_ramp") is True
            and other.get("ramp_path") == "none"
            and other.get("near_ramp") is False
        ):
            return side["ramp_path"]


def corridor_check(obs, proof, confirmation=None):
    """Require agreement on the same proposed body-width corridor."""
    if confirmation:
        side = disputed_side(obs, proof)
        if side and confirmation.get("ramp_path") in ("blocked", "unknown"):
            return dict(
                obs,
                clear_leg=False,
                turn_obstructed=confirmation.get("ramp_path") == "blocked",
                corridor_issue="补充全图显示通路受阻或无法确认，保持停车并重新核对可见平地",
            )
        if side and not confirmation.get("visible"):
            return dict(
                obs,
                clear_leg=False,
                corridor_issue="补充全图未确认地标，停车重查目标和通路",
            )
        if (
            side
            and confirmation.get("visible")
            and confirmation.get("near_ramp") is True
            and confirmation.get("ramp_path") == side
        ):
            return dict(obs, ramp_path=side, near_ramp=True, side_verified=True)
    first, second = obs.get("ramp_path"), proof.get("ramp_path")
    near = obs.get("near_ramp") or proof.get("near_ramp")
    if not first or not second:
        return dict(obs, near_ramp=bool(near))
    if "blocked" in (first, second) or "unknown" in (first, second):
        return dict(
            obs,
            clear_leg=False,
            turn_obstructed="blocked" in (first, second),
            corridor_issue="行进或转身范围可能涉及坡道，未核实平坦通路",
        )
    if first != second or (near and first == "none"):
        return dict(
            obs, clear_leg=False, corridor_issue="两次实况对坡道与通路的位置判断不一致"
        )
    return dict(
        obs,
        near_ramp=bool(near),
        side_verified=first in ("ramp_on_left", "ramp_on_right") and proof["visible"],
    )


def approach_angle(aim_x):
    """Incremental yaw toward a clear floor patch, not a calibrated camera pose."""
    if not 0 <= aim_x <= 1000:
        raise ValueError("画面方向超出范围")
    delta = 500 - aim_x
    return 0 if abs(delta) <= 85 else round(max(-40, min(40, delta * 0.10)))


def departure_angle(obs, old, map_degrees):
    """A single stationary look toward the new target before starting a leg."""
    if old is None or not (
        obs.get("semantic")
        and obs.get("action") == "navigate"
        and obs.get("target_visible")
        and obs.get("target_consistent")
    ):
        return 0
    yaw = approach_angle(obs["aim_x"])
    if (
        abs(yaw) < 10
        or old * yaw > 0
        or abs(wrap(old - math.radians(yaw))) <= EXIT_MARGIN
    ):
        return 0
    if map_degrees is not None and abs(map_degrees - yaw) > 20:
        return 0
    return yaw


class Progress:
    """Request a new view when translation becomes an unplanned rotation."""

    def __init__(self, intentional_turn=False):
        self.turn_limit = math.radians(135 if intentional_turn else 90)
        self.anchor = None
        self.last = None
        self.sweep = 0

    def loop(self, pose):
        if self.anchor is None or self.anchor.distance(pose) > 0.45:
            self.anchor = self.last = pose
            self.sweep = 0
        self.sweep += abs(wrap(pose.yaw - self.last.yaw))
        self.last = pose
        return self.sweep >= self.turn_limit


SKILLS = {
    "go": "navigate_to_landmark",
    "return": "return_to_start",
    "revisit": "revisit_place",
    "follow": "follow_person",
    "recall": "search_person",
    "turn": "turn_relative",
    "face": "face_landmark",
    "help": "observe_scene",
}


def landmark_goal(goal):
    """Remove a departure clause, retaining the destination and its modifiers."""
    match = re.match(
        r"^从.+?(?:前往|走到|抵达|到达|移动到|行至|走向|驶向)\s*(.+)$", goal.strip()
    )
    return match[1] if match else goal


# A fixed reference belongs to the goal even after turning or losing sight.
# Extract only an explicit "<reference> 旁/侧 的 <target>" relation.
_REFERENCE = re.compile(
    r"(?P<color>[白黑红黄蓝绿灰棕紫橙粉金银木]色?)?(?:的)?"
    r"(?P<anchor>(?:双开|单开|对开|双扇|双|大|小|玻璃|推拉|防火|卷帘)*门|立柱|柱子|前台|柜台|服务台|讲台|书架|展柜|窗户|沙发|楼梯|电梯|桌子|办公桌|墙壁|墙)"
    r"(?:的)?(?:旁边?|边上?|左侧|右侧|左边|右边|前面|后面|附近|近旁)(?:的)?"
    r"(?=[一-龥A-Za-z0-9]{2,})"
)


def landmark_reference(goal):
    text = re.sub(r"(?:并?停下|并?停车|停稳|停下来)[。！ ]*$", "", landmark_goal(goal))
    return _REFERENCE.search(text)


def reference_conflict(goal, obs, *, established=False):
    """First binding must ground the requested reference in the current target description."""
    if not (
        obs.get("target_visible")
        and obs.get("semantic")
        and obs.get("action") in ("navigate", "arrived")
    ):
        return
    match = landmark_reference(goal)
    if not match:
        return
    color, anchor = match.groups()
    name = (color or "") + anchor
    if anchor.endswith("门"):
        # Ignore size and door-leaf wording but retain a requested material.
        anchor = r"(?:大|小|双开|单开|对开|双扇|双|推拉)*" + re.sub(
            "大|小|双开|单开|推拉", "", anchor
        )
        anchor += r"(?:板|体|扇|框)?"
    elif anchor in ("立柱", "柱子"):
        anchor = r"(?:立柱|柱子|柱体|柱)"
    elif anchor == "墙壁":
        anchor = r"墙壁?"
    prefix = color[0] + r"色?的?" if color else ""
    identity = "。".join(obs.get(k) or "" for k in ("target_identity", "evidence"))
    wanted = re.search(r"([左右])(?:侧|边)", match[0])
    grounded = False
    for part in re.split(r"[，。；,;]", identity):
        if re.search(r"远离|相距很远|并不靠近", part) and re.search(
            prefix + anchor, part
        ):
            return f"候选明确远离{name}"
        if re.search(
            r"远处|未见|不在|并非|看不清|无法|没有|不确定|背景|远景|未清晰|不可见|出框|遮挡|未能",
            part,
        ):
            continue
        if color and not re.search(prefix + anchor, part):
            other = (
                "[白黑红黄蓝绿灰棕紫橙粉金银木]".replace(color[0], "")
                + r"色?的?"
                + anchor
            )
            if re.search(other + r"的?[左右旁边侧附近]", part) or re.search(
                r"(?:紧贴|紧靠|紧邻|挨着)" + other, part
            ):
                return f"候选相邻参照与{name}颜色不同"
        for hit in re.finditer(prefix + anchor, part):
            relation = re.match(
                r"的?(?:紧)?([左右])(?:侧|边|下|上|方)?", part[hit.end() :]
            )
            inverse = re.search(
                r"([左右])(?:侧|边)(?:紧邻|紧挨着?|紧靠|贴着)(?:一扇)?$",
                part[: hit.start()],
            )
            if wanted and inverse and not relation:
                if inverse[1] == wanted[1]:
                    return f"候选在{name}的另一侧"
                grounded = True
            elif wanted and relation:
                if relation[1] != wanted[1]:
                    return f"候选在{name}的另一侧"
                grounded = True
            elif not wanted:
                grounded |= bool(
                    re.match(
                        r"的?(?:[左右前后旁边侧下上]|外侧|内侧|附近|近旁|门框|处|框)",
                        part[hit.end() :],
                    )
                    or re.search(
                        r"(紧贴|紧靠|靠近|紧邻|挨着|贴着|贴近)$", part[: hit.start()]
                    )
                )
    state = obs.get("anchor_state")
    if state == "ambiguous":
        return "当前有多个候选，需换视角消歧"
    if state == "contradicted" and not grounded:
        return f"当前实况与{name}关系冲突"
    if grounded or (
        (established or state == "adjacent") and obs.get("target_consistent") is True
    ):
        return
    if wanted:
        return f"需要看清候选与{name}的{wanted[1]}侧关系"
    return f"尚未绑定原目标，优先从{name}附近寻找"


class Landmark:
    """One physical object per go step. Rays can veto a match, never prove arrival."""

    def __init__(self):
        self.photo = None
        self.identity = None
        self.goal_en = None
        self.arrival_label = None
        self.mismatch_views = deque(maxlen=3)
        self.last_base = 0
        self.last_ray = None
        self.arrival_ray = None
        self.last_view = None
        self.interval = 2.0
        self.independent = False
        self.terrain = False

    def reference_issue(self, goal, obs, *, prior_sighting=False):
        # The disambiguator selects an instance. It is not a second destination.
        return reference_conflict(
            goal,
            obs,
            established=bool(
                (self.identity and self.photo)
                or (prior_sighting and obs.get("anchor_state") == "same_sighting")
            ),
        )

    def note_terrain(self, obs):
        # Once either view reports a ramp or uncertainty, keep independent
        # checks for the rest of this landmark, even if it leaves the image.
        self.terrain |= bool(obs.get("near_ramp") or obs.get("ramp_path") != "none")

    def can_verify_locally(self, obs, pose, generation, support):
        return bool(
            self.independent
            and not self.terrain
            and self.last_view
            and self.last_ray
            and pose
            and self.last_ray[2] == generation
            and obs.get("ramp_path") == "none"
            and obs.get("near_ramp") is False
            and obs.get("clear_leg")
            and obs.get("target_consistent")
            and support is not None
            and support >= 0.80
        )

    def search(self, obs):
        if (
            self.goal_en
            and obs.get("endpoint_kind", "approach") == "approach"
            and obs.get("semantic")
            and obs.get("proximity") in ("absent", "uncertain")
            and obs["action"] == "navigate"
            and not obs.get("target_visible")
        ):
            return dict(
                obs,
                instruction=f"Look for {self.goal_en}, approach it and stop nearby.",
            )
        return obs

    def repeat_mismatch(self, pose, generation, x, support):
        """Two adverse matches from the same sightline call for a new view."""
        if not pose or support is None or not x:
            return False
        rows = self.mismatch_views
        if rows:
            origin, epoch, anchor, _ = rows[0]
            if (
                generation != epoch
                or origin.distance(pose) > 0.10
                or abs(wrap(pose.yaw - origin.yaw)) > 0.09
                or abs(x - anchor) > 80
            ):
                rows.clear()
        rows.append((pose, generation, x, support))
        return sum(s < 0.60 for _, _, _, s in rows) >= 2

    def conflict(self, obs, pose, generation, support=None):
        if obs["action"] not in ("navigate", "arrived"):
            return
        box = obs.get("target_box")
        if (
            obs["action"] == "navigate"
            and obs.get("target_visible")
            and isinstance(box, list)
            and len(box) == 4
            and obs.get("base_y")
            and abs(box[3] - obs["base_y"]) > 180
        ):
            return "目标框与目标底部位置矛盾，不能据此继续接近"
        # After a near candidate, a stationary recheck must not send us
        # across the room to the next instance of the same category.
        if self.arrival_ray and pose:
            anchor, angle, epoch = self.arrival_ray
            if generation == epoch and anchor.distance(pose) <= 0.20:
                if obs["action"] == "navigate" or not obs.get("target_visible"):
                    return "已在近处核验原目标，停车观察期间不能转去远处同类物体"
                if "target_x" in obs and abs(
                    wrap(bearing(pose, obs["target_x"]) - angle)
                ) > math.radians(28):
                    return "近景复核方位与已锁定目标不一致，需重新对准原目标"
        if not obs.get("target_visible"):
            if self.photo and not (
                obs["action"] == "navigate"
                and obs.get("semantic")
                and self.goal_en
                and obs.get("proximity") in ("absent", "uncertain")
            ):
                return "原地标已离开视野，不能改去同类物体"
            return
        if obs.get("target_consistent") is False:
            return "与本段选定的地标或其固定背景不符"
        if support is not None and support < 0.60:
            return "目标区域与上一次实况明显不符，不能跟随相似物继续前进"
        if not self.last_ray or not pose or "target_x" not in obs:
            return
        old, angle, epoch = self.last_ray
        if epoch != generation or old.distance(pose) < 0.45:
            return
        # Both observations of a static point must be on the same side of
        # the line joining the two camera positions. Allow for box/pose error.
        travel = math.atan2(pose.y - old.y, pose.x - old.x)
        now = bearing(pose, obs["target_x"])
        # A nearby static instance must be near the original forward ray.
        # Allow for imprecise box centres, odometry drift and stand-off distance.
        if obs["action"] == "arrived" and obs.get("proximity") == "near":
            delta = wrap(travel - angle)
            distance = old.distance(pose)
            miss = distance * abs(math.sin(delta)) if math.cos(delta) > 0 else distance
            if miss > 2.0 + distance * math.sin(math.radians(12)):
                return "候选近景偏离原目标观测方向，需找回原地标"
        a, b = math.sin(angle - travel), math.sin(now - travel)
        if a * b < 0 and min(abs(a), abs(b)) > 0.15 and abs(wrap(now - angle)) > 0.5:
            return "目标方位与上一视角和实际行进方向冲突，可能已走过目标"

    def accept(self, obs, pose, generation, photo):
        if not obs.get("target_visible") or not obs.get("target_identity"):
            return
        if (
            obs.get("action") == "arrived"
            and obs.get("target_consistent")
            and obs.get("goal_en")
        ):
            self.arrival_label = obs["goal_en"]
        elif obs.get("action") == "navigate":
            self.arrival_label = None
        first = self.photo is None
        if first:
            self.photo, self.identity = photo, obs["target_identity"]
            self.goal_en = obs.get("goal_en")
        self.last_view = photo, obs["target_x"]
        self.last_base = obs.get("base_y", 0)
        if pose:
            self.last_ray = pose, bearing(pose, obs["target_x"]), generation
        # Camera-specific cue for when to take another look, not a range estimate.
        y = obs["base_y"]
        # Keep only the verified near station's direction for the next
        # departure. It can contradict a proposed path, never prove it clear.
        previous = self.arrival_ray
        self.arrival_ray = None
        if pose and obs.get("action") == "arrived":
            if y >= 650:
                self.arrival_ray = self.last_ray
            elif not y and previous:
                # Missing base is unknown. Keep a measured near bearing only
                # for a second stationary confirmation of the same landmark.
                origin, ray, epoch = previous
                if (
                    generation == epoch
                    and origin.distance(pose) <= 0.10
                    and abs(wrap(pose.yaw - origin.yaw)) <= math.radians(5)
                    and abs(wrap(self.last_ray[1] - ray)) <= EXIT_MARGIN
                ):
                    self.arrival_ray = previous
        close = y >= 650 or (not first and y >= 560)
        self.interval = 0.70 if close else 1.2 if y >= 530 or y == 0 else 2.0


class Executive:
    def __init__(self):
        self.branches = BranchBook()
        self.step = None
        self.replan = None
        self.exit_landmark = None
        self.landmark = Landmark()
        self.seen_goal = False
        self.mode = "Navigate"
        self.state = "规划"
        self.skill = "observe_scene"
        self.visits = Counter()
        self.retries = Counter()
        self.recent = deque(maxlen=8)
        self.rankings = deque(maxlen=3)
        self.previous = None
        self.sightings = {}
        self.cue_history = {}
        self.look_attempts = 0
        self._looks = []
        self.ambiguous_cues = set()
        self.inspection_start = self.handoff = None
        self.departure = None
        self.translation_requested = False

    def enter(self, step, task):
        if self.step == step:
            return
        self.branches = BranchBook()
        self.exit_landmark = (
            self.landmark
            if self.step == step - 1
            and task["kind"] == "go"
            and self.landmark.arrival_ray
            else None
        )
        # A previous stationary inspection may have turned the camera away
        # from the next goal. Keep its pre-turn pose for one adjacent leg.
        self.handoff = (
            self.inspection_start
            if self.step == step - 1 and task["kind"] == "go" and self.landmark.last_ray
            else None
        )
        self.inspection_start = None
        self.step = step
        self.replan = None
        self.landmark = Landmark()
        self.departure = None
        self.translation_requested = False
        self.seen_goal = False
        self.alignments = 0
        self.look_attempts = 0
        self._looks.clear()
        self.pending_aim = None
        self.visits.clear()
        self.retries.clear()
        self.recent.clear()
        self.previous = None
        kind = task["kind"]
        self.skill = SKILLS[kind]
        self.mode = (
            "Tracking"
            if kind in ("follow", "recall")
            else "Route Follow"
            if kind in ("return", "revisit")
            else "Explore"
            if task.get("explore")
            or re.search(
                r"寻找|找一|找个|找到|搜索|探索|查找|去找|find|explore",
                task["goal"],
                re.I,
            )
            else "Navigate"
        )
        self.state = "定位"

    def looks_at(self, pose, generation):
        # VLFM's position/action history, scoped to one goal and odometry
        # frame. Use the same spatial neighbourhood as RecoveryHistory.novel
        # so crossing a rounded occupancy cell never creates a new budget.
        return [
            (origin, heading)
            for origin, epoch, heading in self._looks
            if epoch == generation and origin.distance(pose) < 0.45
        ]

    def can_look(self, pose, generation, angle=None):
        if not pose:
            return False
        local = self.looks_at(pose, generation)
        if len(local) >= 2:
            return False
        for origin, heading in local:
            if origin.distance(pose) < 0.35 and abs(
                wrap(pose.yaw - origin.yaw)
            ) < math.radians(10):
                return False
            if angle is not None and abs(
                wrap(pose.yaw + math.radians(angle) - heading)
            ) < math.radians(9):
                return False
        return True

    def record_look(self, pose, generation, angle):
        # Count only a completed, acknowledged turn. Use compass direction,
        # not the relative turn sign, to recognise the same view on return.
        self._looks.append((pose, generation, wrap(pose.yaw + math.radians(angle))))
        self.look_attempts = len(self.looks_at(pose, generation))

    def visit(self, pose, generation=None):
        if not pose:
            return
        if generation is not None:
            self.look_attempts = len(self.looks_at(pose, generation))
        cell = (round(pose.x), round(pose.y), round(pose.yaw / (math.pi / 4)) % 8)
        self.visits[cell] += 1
        if not self.recent or cell != self.recent[-1]:
            self.recent.append(cell)
        self.previous = pose

    def left_previous(self, pose, generation):
        if pose is None:
            return False
        if self.departure is None:
            self.departure = (pose, generation)
        origin, original_generation = self.departure
        # Evidence of departure only, never a distance-based arrival criterion.
        return (
            self.translation_requested
            and generation == original_generation
            and origin.distance(pose) > 0.20
        )

    def exit_bearing(self, pose, generation):
        if not self.exit_landmark:
            return None
        origin, ray, epoch = self.exit_landmark.arrival_ray
        if not pose:
            return None
        if generation != epoch or pose.distance(origin) >= 0.5:
            self.exit_landmark = None
            return None
        return wrap(ray - pose.yaw)

    def exit_issue(self, obs, pose, generation):
        if obs["action"] != "navigate":
            return None
        angle = self.exit_bearing(pose, generation)
        if angle is None:
            return None
        if obs.get("semantic"):
            # The same image column can contain goals at different depths.
            # No exit clearance is inferred from the semantic observation.
            return None
        clearance = obs.get("exit_path")
        if clearance not in ("clear", "turn_only"):
            return "未看清上一站旁的转身空间与离站通路，保持停车"
        yaw = approach_angle(obs["aim_x"])
        if not yaw and clearance != "clear":
            return "正前方不能直接离站，需明确侧面可转向的开阔通路"

    def leg_done(self, pose):
        return (
            self.previous is not None
            and pose.distance(self.previous) >= self.landmark.interval
        )

    def note(self, step, x, pose, photo, generation):
        # Keep distinct rays at the same observation point. One late detection
        # must not silently replace the target with another instance.
        history = self.cue_history.setdefault(step, deque(maxlen=6))
        if pose:
            ray = bearing(pose, x)
            nearby = [
                a
                for a, p, g, t in history
                if g == generation and p.distance(pose) < 0.22 and t is not photo
            ]
            history.append((ray, pose, generation, photo))
            if nearby:
                same = sum(abs(wrap(a - ray)) < 0.17 for a in nearby)
                different = sum(abs(wrap(a - ray)) > 0.42 for a in nearby)
                if different and different >= 1 + same:
                    self.ambiguous_cues.add(step)
                    self.sightings.pop(step, None)
                    return
        self.ambiguous_cues.discard(step)
        self.sightings[step] = x, pose, photo, generation

    def recall(self, pose, generation):
        if self.step not in self.sightings:
            return None
        x, old, photo, origin = self.sightings[self.step]
        cue = dict(step=self.step, image_x=x)
        # A monocular observation has no depth. Discard the direction after
        # significant translation or odometry reset, keep the appearance.
        if pose and old and origin == generation and old.distance(pose) <= 0.65:
            ray = old.yaw + math.radians((500 - x) * 0.10)
            cue["bearing_deg"] = round(math.degrees(wrap(ray - pose.yaw)))
        return cue, photo

    def look_direction(self, pose, generation):
        """A local bearing proposes a camera view, never a traversable path."""
        if not pose:
            return None
        if self.landmark.last_ray:
            old, ray, epoch = self.landmark.last_ray
            if epoch != generation or old.distance(pose) > 0.65:
                return None
            angle = round(math.degrees(wrap(ray - pose.yaw)))
            source = "lock"
        else:
            cue = self.recall(pose, generation)
            if not cue or "bearing_deg" not in cue[0]:
                return None
            angle = cue[0]["bearing_deg"]
            source = "sighting"
        if abs(angle) < 10:
            return None
        return max(-40, min(40, angle)), source

    def earlier_sighting(self, pose, generation):
        """Select a forward observation superseded by a nearby empty view."""
        history = self.cue_history.get(self.step)
        if (
            not pose
            or not history
            or len(history) < 2
            or self.translation_requested
            or self.landmark.last_ray
            or self.step in self.ambiguous_cues
        ):
            return
        latest, station, epoch, _ = history[-1]
        if (
            epoch != generation
            or station.distance(pose) > 0.35
            or abs(wrap(latest - station.yaw)) > 0.42
        ):
            return
        for ray, origin, g, photo in reversed(list(history)[:-1]):
            if g != generation or origin.distance(station) < 0.75:
                continue
            approach = math.atan2(station.y - origin.y, station.x - origin.x)
            if abs(wrap(ray - approach)) > 0.45 or abs(wrap(ray - latest)) < 1.2:
                continue
            return ray, origin, photo

    def alternate_view(self, pose, generation):
        cue = self.earlier_sighting(pose, generation)
        if cue and self.look_attempts < 2:
            delta = round(math.degrees(wrap(cue[0] - pose.yaw)))
            if abs(delta) >= 12:
                return max(-85, min(85, delta)), "earlier_sighting"

    def restore_sighting(self, pose, generation):
        cue = self.earlier_sighting(pose, generation)
        if cue:
            ray, origin, photo = cue
            x = round(500 - 10 * math.degrees(wrap(ray - origin.yaw)))
            self.sightings[self.step] = (x, origin, photo, generation)

    def handoff_view(self, pose, generation):
        """Look back into the approach scene before retracing an old camera path."""
        if (
            not pose
            or not self.handoff
            or self.translation_requested
            or self.landmark.last_ray
            or self.step not in self.sightings
            or self.look_attempts >= 2
        ):
            return None
        before, epoch = self.handoff
        x, old, _, seen_epoch = self.sightings[self.step]
        if (
            epoch != generation
            or seen_epoch != generation
            or not old
            or before.distance(pose) > 0.25
            or old.distance(before) <= 0.65
        ):
            return None
        # Only use an earlier ray as a search sector when we actually
        # advanced toward it. Its depth and current pixel are unknown.
        travel = math.atan2(before.y - old.y, before.x - old.x)
        side = wrap(bearing(old, x) - travel)
        if abs(side) > math.radians(45) or abs(
            wrap(travel - before.yaw)
        ) > math.radians(50):
            return None
        delta = round(math.degrees(wrap(before.yaw - pose.yaw)))
        if not self.look_attempts and 10 <= abs(delta) <= 100:
            return max(-90, min(90, delta)), "handoff"
        if abs(delta) < 10 and abs(side) > math.radians(8):
            return (35 if side > 0 else -35), "sighting_side"
        return None

    def visual_issue(self, obs, stamp=None):
        previous, self.pending_aim = self.pending_aim, None
        visible = obs["target_visible"]
        if obs.get("semantic"):
            if obs["action"] == "arrived" and not visible:
                return "未看见目标，不能确认到达"
            if visible:
                self.seen_goal = True
                if self.mode == "Explore":
                    self.mode = "Navigate"
            return None
        if self.seen_goal and not visible:
            return "已丢失刚刚可见的目标，停车核对当前画面，不沿原指令行走"
        self.seen_goal |= visible
        if obs["action"] == "arrived" and not visible:
            return "目标在当前画面中不可见，不能确认到达"
        if obs["action"] == "navigate":
            if obs.get("corridor_issue"):
                return obs["corridor_issue"]
            if obs.get("ramp_path") in ("unknown", "blocked"):
                return "当前通路与坡道重叠或位置不明确"
            if not obs["clear_leg"]:
                return "看不清下一段通路或转身空间，停车核对"
            if not visible and self.mode != "Explore":
                return "当前地标不可见，不能按历史参照方向行走"
            if (
                not visible
                and self.previous
                and self.branches.repeated(self.previous, obs["aim_x"])
            ):
                return "所选分支已经搜索过，请在当前可见通道中选择其他方向"
            if visible and self.mode == "Explore":
                self.mode = "Navigate"
            if obs.get("side_verified"):
                return None
            if obs.get("near_ramp") or previous:
                x = obs["aim_x"]
                self.pending_aim = (stamp, x)
                if (
                    not previous
                    or stamp is None
                    or previous[0] is None
                    or stamp <= previous[0]
                ):
                    return (
                        "附近有坡道或台阶，换一帧独立核对平坦通道和朝向，不能跨越坡道"
                    )
                old = previous[1]
                if abs(x - old) > 85 or bool(approach_angle(x)) != bool(
                    approach_angle(old)
                ):
                    return "通路方向判断不一致，重新核对平坦通道，不能跨越坡道"
                self.pending_aim = None
        return None

    def recover(self, reason):
        self.retries[reason] += 1
        self.state = "恢复"
        return self.retries[reason] <= 2

    def candidates(self, ranked, pose):
        # Fuse consecutive views only at one stop. A candidate is not a match.
        if (
            not pose
            or not self.previous
            or self.previous.distance(pose) > 0.35
            or abs(wrap(self.previous.yaw - pose.yaw)) > 0.45
        ):
            self.rankings.clear()
        self.rankings.append(dict(ranked))
        sums = Counter()
        for scores in self.rankings:
            sums.update(scores)
        return [(k, round(v / len(self.rankings), 4)) for k, v in sums.most_common(3)]

    def context(self):
        out = dict(
            mode=self.mode,
            state=self.state,
            skill=self.skill,
            coverage=len(self.visits),
            recoveries=sum(self.retries.values()),
            remembered_steps=[
                i + 1 for i in sorted(self.sightings) if self.step is None or i >= self.step
            ],
        )
        if self.replan:
            out["replan"] = self.replan.copy()
        if self.mode == "Explore" and self.recent:
            x, y, h = self.recent[-1]
            out["remaining_branches"] = self.branches.remaining
            if self.previous:
                out.update(self.branches.context(self.previous))
            out["visited_views"] = list(self.recent)
            out["sector_visits"] = {
                name: self.visits[x, y, (h + d) % 8]
                for name, d in (("front", 0), ("left", 1), ("right", -1))
            }
        return out
