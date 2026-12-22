"""Offline scenario runner. Tool results are simulated observations, never robot commands."""

import json
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime

from uni_robot_agent.tools import ToolDef, Toolkit, ToolOutput

ACTIVE = {"running", "paused", "following", "waiting", "searching"}
ROOM = [("door", "穿过入口"), ("fork", "检查走廊岔路"), ("room", "确认会议室 R1")]
RETURN = [("fork", "沿走廊返回"), ("door", "核对入口"), ("start", "确认回到起点")]
REVISIT = [
    ("door", "从入口重新出发"),
    ("fork", "匹配原路线"),
    ("room", "再次确认会议室 R1"),
]
STAGE = [
    ("door", "找到门并进入"),
    ("fork", "穿过走廊"),
    ("desk", "穿过办公桌区"),
    ("stage", "靠近讲台"),
]
SEARCH = [("door", "原地环视"), ("door", "返回最后目击点"), ("door", "检查附近区域")]


def scenario(text, first):
    if not text.strip():
        raise ValueError("请输入任务。")
    unsupported = "模拟演练支持会议室、讲台、跟随黑衣人或红衣人。请选一个示例。"
    person = re.search(r"(黑|红)(?:色)?(?:衣服|衣|外套|上衣)(?:的)?人", text)
    if re.search(r"别|不|停止|取消|禁止|暂停|哪|吗|？|[?]", text) or (
        "红" in text and "黑" in text
    ):
        raise ValueError(unsupported)
    if sum([bool(person), "会议室" in text, "讲台" in text]) > 1:
        raise ValueError(unsupported)
    if (
        "人" in text
        and re.search("找|跟", text)
        and re.search("最初|一开始|原来|第一个|之前的那", text)
    ):
        if not first:
            raise ValueError("本次会话还没有跟随记录。")
        if person and person[1] != first[0]:
            raise ValueError("描述与最初的跟随目标不一致。")
        return "找回", SEARCH, first
    if person and re.search("跟随|跟着|跟上|跟踪", text):
        target = person[1] + "衣人"
        return "跟随", [("door", "确认并跟随" + target)], target
    if not re.search("找|去|到|前往|重访|穿过", text):
        raise ValueError(unsupported)
    if "会议室" in text:
        route = ROOM.copy()
        if any(k in text for k in ("回来", "返回", "回到", "往返", "再去", "再带我去", "重访")):
            route += RETURN
        if any(k in text for k in ("再去", "再带我去", "重访", "再走")):
            route += REVISIT
        return "会议室", route, ""
    elif "讲台" in text:
        return "讲台", STAGE, ""
    raise ValueError(unsupported)


class Mission:
    def __init__(self, path, clock=time.monotonic):
        self.lock = threading.RLock()
        self.clock = clock
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, stamp TEXT, text TEXT, status TEXT, log TEXT)"
        )
        for status in ACTIVE:
            self.db.execute(
                "UPDATE runs SET status='interrupted' WHERE status=?", (status,)
            )
        self.db.commit()
        self.status = "idle"
        self.version = uuid.uuid4().hex
        self.target = self.first = self.text = self.kind = ""
        self.route, self.log, self.path = [], [], ["start"]
        self.index = 0
        self.tools = Toolkit()
        self.tools.register_tools(
            [
                ToolDef(
                    "preview_step",
                    {
                        "name": "preview_step",
                        "description": "执行一个模拟演练步骤",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "node": {"type": "string"},
                                "label": {"type": "string"},
                            },
                            "required": ["node", "label"],
                            "additionalProperties": False,
                        },
                    },
                    self._preview,
                    readonly=True,
                    provider_id="lightrua.preview",
                )
            ]
        )

    @staticmethod
    def _preview(node, label):
        return ToolOutput(obs={"node": node, "label": label, "source": "simulation"})

    def close(self):
        self.db.close()

    def record(self, message):
        self.log.append(
            {"time": datetime.now().strftime("%H:%M:%S"), "message": message}
        )
        self.log = self.log[-100:]
        self.db.execute(
            "UPDATE runs SET status=?,log=? WHERE id=?",
            (self.status, json.dumps(self.log, ensure_ascii=False), self.id),
        )
        self.db.commit()

    def transition(self, status, message, delay=4):
        self.version = uuid.uuid4().hex
        self.status, self.deadline = status, self.clock() + delay
        self.record(message)

    def command(self, action, text="", version=None):
        with self.lock:
            if action != "stop" and version is not None and version != self.version:
                raise ValueError("任务已更新，请核对当前状态再操作。")
            if action == "start":
                kind, route, target = scenario(text, self.first)
                if self.status in ACTIVE:
                    self.transition("replaced", "新指令接管，旧任务结束")
                self.target, self.kind, self.route, self.text = (
                    target,
                    kind,
                    route,
                    text.strip(),
                )
                self.id = uuid.uuid4().hex
                self.index, self.log, self.path = 0, [], ["start"]
                self.db.execute(
                    "INSERT INTO runs VALUES(?,?,?,?,?)",
                    (
                        self.id,
                        datetime.now().strftime("%m-%d %H:%M:%S"),
                        self.text,
                        "running",
                        "[]",
                    ),
                )
                self.transition(
                    "searching" if kind == "找回" else "running",
                    "开始演练 · " + self.route[0][1],
                )
            elif action == "stop" and self.status not in ACTIVE:
                return self.snapshot()
            elif action in ("cancel", "stop") and self.status in ACTIVE:
                self.transition(
                    "cancelled" if action == "cancel" else "stopped",
                    "已撤销所有演练步骤",
                )
            elif action == "pause" and self.status in ACTIVE - {"paused"}:
                self.resume_state = self.status
                self.remaining = max(0, self.deadline - self.clock())
                self.transition("paused", "演练已暂停")
            elif action == "resume" and self.status == "paused":
                self.transition(self.resume_state, "继续演练", self.remaining)
            elif action == "lost" and self.status == "following":
                self.transition("waiting", "目标消失，停车观察 3 秒", 3)
            elif action == "found" and self.status in ("waiting", "searching"):
                self.route = [("door", "确认并跟随" + self.target)]
                self.index = 1
                if self.path[-1] != "door":
                    self.path.append("door")
                self.transition("following", "已重新确认" + self.target)
            else:
                raise ValueError("当前状态无法执行该操作。")
            return self.snapshot()

    def tick(self):
        with self.lock:
            if (
                self.status not in ("waiting", "running", "searching")
                or self.clock() < self.deadline
            ):
                return
            if self.status == "waiting":
                self.index, self.route = 0, SEARCH
                self.transition("searching", "未发现目标，开始原地环视")
                return
            node, label = self.route[self.index]
            result = self.tools.execute_tool(
                "preview_step", dict(node=node, label=label)
            )
            if not result.success:
                self.transition("failed", "Open-RUA 工具执行失败")
                return
            self.index += 1
            self.path.append(result.obs["node"])
            self.deadline = self.clock() + 4
            self.record("演练 · " + result.obs["label"])
            if self.index == len(self.route):
                if self.status == "searching":
                    self.transition("not_found", "附近未找到目标，停车等待新指令")
                elif self.target:
                    self.first = self.first or self.target
                    self.transition("following", "持续跟随" + self.target)
                else:
                    self.transition("done", "路线演练完成")

    def snapshot(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM runs ORDER BY rowid DESC LIMIT 20"
            ).fetchall()
            return dict(
                status=self.status,
                text=self.text,
                version=self.version,
                target=self.target,
                first=self.first,
                kind=self.kind,
                index=self.index,
                path=self.path.copy(),
                steps=self.route,
                events=self.log.copy(),
                calls=self.tools.tool_execution_seq,
                history=[dict(dict(r), log=json.loads(r["log"])) for r in rows],
            )
