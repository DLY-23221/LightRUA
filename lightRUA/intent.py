"""Shared language policy for landmark identity and non-metric stops."""

import re

# Strip only an endpoint modifier. Keep "白门旁的展架" intact.
_END = re.compile(
    r"(?:的?(?:附近|近旁|跟前|旁边|边上|前面|前方|前边|近处|旁)处?)?"
    r"(?:[，, ]*(?:然后|并|再)?停(?:下来|下|车|稳|住))?[。！! ]*$"
)
_SECTOR = re.compile(
    r"^(?:请|再|然后|前往|走到|找到|寻找|靠近|到达|移动到|走向|去往|去)*([左右])前方"
)
_EXPLICIT = re.compile(
    r"穿过|经过|绕过|越过|通过|紧贴|精确|精准|对准|面向|朝向|直行|直走|转向|转身|转弯|左转|右转|后退|倒退"
    r"|[0-9一二三四五六七八九十两半]\s*(?:[厘毫分公]?米|步|度|°|[cm]?m\b|meters?\b)"
    r"|\b(?:past|through|turn|face|cross|exactly)\b",
    re.I,
)


def destination(text):
    text = text.strip()
    return _END.sub("", text).strip() or text


def vicinity_goal(goal):
    """For a go leg, a named landmark implies an approach unless specified otherwise."""
    return bool(goal.strip() and not _EXPLICIT.search(goal))


def search_sector(goal):
    match = _SECTOR.match(goal.strip())
    if match:
        return 35 if match[1] == "左" else -35


def endpoint_kind(goal):
    """Spatial contract for one compiled skill, retaining the full goal for identity."""
    if re.match(r"^(?:请|继续|向前)*(穿过|通过|走过)", goal):
        return "through"
    if re.match(r"^(?:请|继续|向前)*(进入|走进)", goal):
        return "inside"
    if re.search(r"(门口|门外|入口|门前|门边)(?:处)?$", destination(goal)):
        return "threshold"
    return "approach"


def entry_history(frames, step, generation, stamp, pose):
    """Two recent approach views, oldest first. No reuse across a skill or data gap."""
    if not pose:
        return []
    selected = []
    previous = stamp
    for i, g, t, p, pic in reversed(frames):
        # Braking and waiting for still feedback extend only the final interval.
        last = previous == stamp
        if (
            (i, g) != (step, generation)
            or not p
            or not pic
            or not 0 < previous - t <= (3.5 if last else 1.25)
            or stamp - t > 5
        ):
            break
        previous = t
        d = pose.distance(p)
        if (last and d > 0.50) or d > 1.3:
            break
        if d >= 0.23 and (not selected or selected[0][1].distance(p) > 0.32):
            selected.append((t, p, pic))
            if len(selected) == 2:
                return selected[::-1]
    return []


def opening(scene):
    """Negated or distant openings do not support an inspection at the current pose."""
    return any(
        re.search("门洞|敞开|开着的门|门框|入口处|通道开口", part)
        and not re.search(
            "没有|未见|未辨|未发现|未看到|看不到|不见|未能|无法|远处|无(?:明显|清晰|可辨)?门|并非|不是|难以|不能",
            part,
        )
        for part in re.split("[，,。；]", scene)
    )


def inspect_opening(goal, obs):
    """Inspection only, including when STOP came from odometry, not the model."""
    if (
        endpoint_kind(goal) != "threshold"
        or obs.get("entry_side") != "outside"
        or obs.get("room_evidence") == "contradicted"
        or obs.get("target_visible")
    ):
        return False
    evidence = obs.get("evidence", "")
    return bool(
        opening(evidence)
        and re.search("近处|门槛已接近|就在身旁|已到门口", evidence)
        and not re.search("远处|尚未接近|不是目标|门牌不符|编号不符", evidence)
    )


def entry_decision(goal, obs, stopped, *, history=False, probe=False):
    """Evaluate current doorway evidence separately from the room identity."""
    if not stopped or endpoint_kind(goal) != "threshold":
        return
    scene = obs.get("scene", "")
    evidence = obs.get("evidence", "")
    compatible = obs.get("room_evidence") == "compatible"
    side = obs.get("entry_side")
    transition = obs.get("entry_transition") if history else None
    # An observed crossing can explain why the stationary view contains only furniture.
    # A room by itself is never a point to approach.
    if (
        transition == "at_threshold"
        and compatible
        and obs.get("target_consistent")
        and side in ("inside", "outside")
        and not re.search("错误房间|门牌不符|编号不符|深入室内", scene + evidence)
    ):
        return "threshold"
    if transition == "passed" or (side == "inside" and compatible):
        return "inspect"
    if not re.search("门框|房门|门口|入口|玻璃门|敞开|门洞|开口", scene):
        return
    framed = (
        probe
        and compatible
        and side == "outside"
        and obs.get("target_visible")
        and obs.get("target_consistent")
    )
    if not (
        obs.get("base_y", 0) >= (700 if framed else 800)
        and 180 <= obs.get("target_x", 0) <= 820
    ):
        # STOP plus a visible opening warrants looking around from outside.
        # Unknown semantic identity often zeros the target coordinates.
        if (
            not obs.get("base_y")
            and not obs.get("target_visible")
            and opening(scene)
            and obs.get("room_evidence") != "contradicted"
        ):
            return "inspect"
        return
    if re.search(
        "不是目标|另一个|错误房间|门口不在|已经进入|门牌不符|编号不符", scene + evidence
    ):
        return "inspect"
    if (
        obs.get("entry_side", "outside") != "outside"
        or obs.get("room_evidence") == "contradicted"
    ):
        return "inspect"
    if obs.get("target_consistent") and obs.get("target_visible"):
        return "threshold"
    # Generic discovery may use functional context. Never relax a specified room.
    if "room_evidence" in obs:
        generic_room = re.search(
            r"(?:寻找|找到|搜索|找)(?:任意)?一间((?:(?!走到)[一-龥]){2,12})(?:[，,]?走到(?:其|该\1)|的)?(?:门口|入口|门外|门前)",
            goal,
        )
        if (
            generic_room
            and obs["room_evidence"] == "compatible"
            and not re.search("指定|上次|刚才|那间|编号|旁|侧|号|第|对面|楼|层", goal)
        ):
            return "threshold"
        return "inspect"
    # Older recordings have only scene text.
    generic = re.search(
        r"(?:寻找|找到|搜索|找)(?:一间|任意一间)会议室(?:[，,]?走到(?:其|该会议室)|的)?(?:门口|入口|门外|门前)",
        goal,
    )
    furniture = re.search("会议桌|长桌|成排.*桌|桌.*椅", scene)
    if (
        generic
        and furniture
        and not re.search(
            "餐厅|教室|食堂|办公室|卫生间|不是会议室|指定|上次|刚才|那间|编号",
            scene + evidence + goal,
        )
    ):
        return "threshold"
    return "inspect"


def recent_target(text):
    """An explicit reference to a completed visit, not just a similar place name."""
    found = re.fullmatch(
        r"(?:请)?(?:前往|去往|再去一次|再去|重访|去|回到|返回|走到)?"
        r"(上次|上个任务|上一趟|上一次任务|上一次)(?:中)?(?:去过|找到|走到|到达|访问过)?的?"
        r"([一-龥a-zA-Z0-9]{2,48})",
        destination(text),
    )
    if found and not re.search(
        "那个|那间|那些|地方|那里|目标|或者|如果|不要|然后|并|禁止|否则|跟随|原路|地点|再去|返回|起点|之前|之后",
        found[2],
    ):
        return found[1], found[2]
