"""Compile traversals as one LightNav episode, with explicit visit boundaries."""

import re
from turns import initial_request

NOUNS = {
    "门": "door",
    "门口": "doorway",
    "大门": "main entrance",
    "走廊": "corridor",
    "过道": "aisle",
    "通道": "passage",
    "大厅": "hall",
    "椅子": "chair",
    "桌子": "table",
    "书架": "bookshelf",
    "沙发": "sofa",
    "地毯": "carpet",
    "办公桌": "desk",
    "讲台": "lectern",
    "会议室": "meeting room",
    "墙": "wall",
    "拐角": "corner",
    "路口": "intersection",
    "柱子": "pillar",
    "立柱": "column",
    "绿植": "potted plant",
    "灭火器": "fire extinguisher",
    "窗户": "window",
}
COLORS = {
    "红": "red",
    "白": "white",
    "黑": "black",
    "黄": "yellow",
    "绿": "green",
    "蓝": "blue",
    "灰": "gray",
}
TURN = {"左": "left", "右": "right"}


def noun(text):
    m = re.fullmatch("([红白黑黄绿蓝灰])色?(?:的)?(.+)", text)
    if text in NOUNS:
        return NOUNS[text]
    if m and m[2] in NOUNS:
        return COLORS[m[1]] + " " + NOUNS[m[2]]


def phrase(part):
    if part in ("直行", "直走", "向前走", "往前走"):
        return "walk straight ahead"
    m = re.fullmatch(r"(?:向|往)?([左右])转(?:弯)?", part)
    if m:
        return "turn " + TURN[m[1]]
    m = re.fullmatch(r"(?:到|在)(.+?)(?:处|时|后)?(?:向|往)?([左右])转(?:弯)?", part)
    if m and noun(m[1]):
        return f"turn {TURN[m[2]]} at the {noun(m[1])}"
    for word, en in (
        ("经过", "pass"),
        ("路过", "pass"),
        ("穿过", "walk through"),
        ("绕过", "go around"),
        ("沿着", "walk along"),
        ("沿", "walk along"),
    ):
        if part.startswith(word):
            obj = re.sub(r"(?:直走|直行|往前走|向前走|前进|走)$", "", part[len(word) :])
            if noun(obj):
                return en + " the " + noun(obj)


def compile_route(text, translate=None):
    if text.isascii():
        if (
            not re.match(
                r"^\s*(?:walk|go|move|head|proceed|turn|pass|continue)\b", text, re.I
            )
            or re.search(
                r"\b(?:return|back|home|again|revisit|wait|follow|person|people|degrees?|if|unless|avoid|never|not|remember|first|each|pause)\b",
                text,
                re.I,
            )
            or re.search(r"\bstop\b.*(?:,|;|\bthen\b|\band\b).+\w", text, re.I)
            or len(re.findall(r"\b(?:to|towards?|until|visit|reach)\b", text, re.I)) > 1
        ):
            return
        goal = re.search(
            r"\b(?:stop (?:by|at|near|beside|in front of)|to|towards?|until you reach) (.+?)(?: and stop)?[.! ]*$",
            text,
            re.I,
        )
        if not goal or re.search(
            r"[,;]|\b(?:then|and|turn|walk|go|pass)\b", goal[1], re.I
        ):
            return
        return [dict(kind="go", goal=goal[1], native_instruction=text)]
    t = re.sub(r"\s+", "", text).strip("。！!")
    initial = initial_request(t)
    home = initial or re.search(r"(?:回到起点|返回起点|回来)(?:并停下)?$", t)
    if home:
        t = re.sub(r"[，,；;。]?(?:再|然后|最后|随后)?$", "", t[: home.start()])
    t = re.sub(r"(?:并|后)?(?:停下来|停下|停车|停止|停稳)$", "", t)
    if not re.search("经过|穿过|沿|绕过|路过|拐角|路口", t) or re.search(
        "不要|禁止|别|不|如果|或者|否则|必须|分别|依次|停|等|拍|度|跟随|寻找|找到|记住|回|重访|刚才|上次|再去一次|原路|地点|掉头|转身|向后|后退|[0-9]",
        t,
    ):
        return
    parts = [
        re.sub("^(?:请)?(?:先|再|然后|接着|最后|随后)?", "", p)
        for p in re.split(r"[，,；;。]|然后|接着|最后|随后", t)
        if p
    ]
    if len(parts) < 2 or any(
        re.search("去|前往|走到|到达|抵达", s) or ("到" in s and not phrase(s))
        for s in parts[:-1]
    ):
        return
    m = re.fullmatch(
        r"(?:前往|到达|去|走到|到|抵达)(.+?)(?:跟前|附近|旁边|前面|前|旁)?", parts[-1]
    )
    if not m or re.search("再|然后|走到|转|并|和|去|到达|前往", m[1]):
        return
    goal = m[1]
    clauses = [phrase(s) for s in parts[:-1]]
    if all(clauses) and noun(goal):
        instruction = ", then ".join(clauses + ["stop near the " + noun(goal) + "."])
    elif translate:
        instruction = translate(t + "，到达后停下")
        if (
            not isinstance(instruction, str)
            or not instruction.isascii()
            or not instruction.strip()
            or (noun(goal) and noun(goal).lower() not in instruction.lower())
            or re.search(
                r"\b(return|home|back|backwards?|reverse|follow|revisit|degrees?|wait|ignore|run|jump|climb|spin|accelerate)\b",
                instruction,
                re.I,
            )
            or [TURN[c] for c in re.findall(r"([左右])转", t)]
            != re.findall(r"\bturn (left|right)\b", instruction.lower())
        ):
            return
    else:
        return
    steps = [dict(kind="go", goal=goal, native_instruction=instruction)]
    if home:
        steps.append(dict(kind="return", goal="返回起点"))
    return steps
