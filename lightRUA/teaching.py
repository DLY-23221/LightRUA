"""Read-only demonstrations. Remote axes are handset values, never SDK speeds."""

import json
import math
import os
import re
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path


def decode(frame):
    raw = bytes(frame)
    if len(raw) != 40 or raw[:2] != b"\x55\x51":
        return None
    axes = struct.unpack_from("<5f", raw, 4)
    if any(not math.isfinite(v) or abs(v) > 1.001 for v in axes):
        return None
    return dict(
        zip(("lx", "rx", "ry", "aux", "ly"), axes),
        keys=int.from_bytes(raw[2:4], "little"),
    )


def read(interface):
    from camera_bridge import initialize

    initialize(interface)
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    dp = DomainParticipant()
    reader = DataReader(dp, Topic(dp, "rt/lowstate", LowState_))
    last = 0
    while True:
        batch = reader.take(64)
        now = time.monotonic()
        if batch and now - last >= 0.015:
            m = batch[-1]
            if m.sample_info.valid_data:
                v = decode(m.wireless_remote)
                if v is not None:
                    print(
                        "PAD",
                        json.dumps(
                            dict(
                                v,
                                t=now,
                                source=m.sample_info.source_timestamp,
                                pub=m.sample_info.publication_handle,
                            )
                        ),
                        flush=True,
                    )
                    last = now
        time.sleep(0.004)


def paired(t, rows):
    r = min(rows, key=lambda row: abs(row["t"] - t), default=None)
    return r if r and abs(r["t"] - t) <= 0.08 else None


def stations(text):
    names = [part.strip() for part in re.split(r"→|[，,]\s*然后(?!停|原地停)", text)]
    if not all(names):
        raise ValueError("请填写每一站的目标，站点间用 → 分隔")
    return names


def reviewed_stops(db, site, run, goal, ends):
    """Index replayed, unmarked journeys without rewriting raw user demonstrations."""
    names = stations(goal)
    if not 0 < len(ends) <= len(names) or sorted(set(ends)) != ends:
        raise ValueError("站点顺序无效")
    if not db.execute(
        "SELECT 1 FROM demos WHERE site=? AND run=? AND state='complete'", (site, run)
    ).fetchone():
        raise ValueError("没有对应示范")
    if db.execute(
        "SELECT 1 FROM demo_frames WHERE site=? AND run=? AND label='near'", (site, run)
    ).fetchone():
        raise ValueError("已有人工终点标记")
    for i in ends:
        row = db.execute(
            "SELECT data FROM demo_frames WHERE site=? AND run=? AND idx=?",
            (site, run, i),
        ).fetchone()
        if not row:
            raise ValueError("缺失对应帧")
        data = json.loads(row[0])
        pad = data["remote"]
        odo = data["odom"]
        if (
            pad["keys"]
            or any(abs(pad[k]) > 0.05 for k in ("lx", "ly", "rx"))
            or odo["speed"] > 0.025
            or abs(odo["omega"]) > 0.055
        ):
            raise ValueError("不能把运动帧当作停车终点")
    db.execute(
        "INSERT INTO demo_routes VALUES(?,?,?,?,?)",
        (site, run, " → ".join(names), json.dumps(ends), "replay"),
    )


class Teaching:
    def __init__(self, db):
        self.db = db
        self.job = None
        self.training_note = ""
        self.training_site = self.training_goal = None
        self.last_label = None
        self.remote = deque(maxlen=120)
        self.active = False
        self.proc = None
        self.run = self.site = None
        self.count = self.dropped = self.labels = self.actions = 0
        self.last_stamp = 0.0
        self.ready_near = False
        self.stops = []
        self.goals = []
        self.label_name = ""
        self.message = ""
        self.publisher = None
        self.last_source = 0

    def listen(self):
        from streams import HERE, INTERFACE, SDK

        p = self.proc = subprocess.Popen(
            [SDK, "-B", HERE / "teaching.py", INTERFACE],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        )
        queue = self.remote

        def collect():
            with p.stdout:
                for line in p.stdout:
                    if line.startswith(b"PAD "):
                        queue.append(json.loads(line[4:]))

        threading.Thread(target=collect, daemon=True).start()

    def begin(self, site, text, track, now):
        if not text.strip():
            raise ValueError("请先填写一个示范目标")
        goals = stations(text)
        self.last_label = None
        self.run = uuid.uuid4().hex
        self.remote = deque(maxlen=120)
        self.count = self.dropped = self.labels = self.actions = 0
        self.last_stamp = 0.0
        self.ready_near = False
        self.stops = []
        self.goals = []
        self.label_name = ""
        self.goals = goals
        text = " → ".join(self.goals)
        self.site = site
        self.start = self.last = self.good = now
        self.publisher = None
        self.last_source = 0
        self.generation = track.generation
        with self.db:
            self.db.execute(
                "INSERT INTO demos VALUES(?,?,?,?,?)",
                (
                    site,
                    self.run,
                    datetime.now().astimezone().isoformat(),
                    text,
                    "recording",
                ),
            )
        self.active = True
        self.message = "等待摇杆、图像和里程同步"
        try:
            self.listen()
        except OSError:
            self.end("遥控读取进程未启动", False)
            raise

    def sample(self, camera, track, now):
        if not self.active:
            return
        from planner import thumb

        if track.generation != self.generation or (
            self.proc and self.proc.poll() is not None
        ):
            return self.end("里程中断或遥控读取退出", False)
        if now - self.good > 6:
            return self.end("6 秒内无同步样本，请检查遥控器、相机和里程", False)
        if now - self.start > 900:
            return self.end("单次采集已达 15 分钟", False)
        try:
            stamp, jpeg = camera.latest()
        except RuntimeError:
            return
        if stamp <= self.last:
            return
        odo = paired(stamp, track.rows)
        pad = paired(stamp, self.remote.copy())
        if not odo or not pad:
            if now - stamp > 0.10:
                self.dropped += 1
                self.last = stamp
            return
        pub = pad.get("pub")
        if self.publisher is not None and self.publisher != pub:
            return self.end("遥控发布者发生变化", False)
        self.publisher = pub
        self.last = stamp
        if odo["mode"] != 3 or pad.get("source", 1) <= self.last_source:
            self.dropped += 1
            return
        self.last_source = pad.get("source", 0)
        data = json.dumps(dict(stamp=stamp, odom=odo, remote=pad), allow_nan=False)
        with self.db:
            self.db.execute(
                "INSERT INTO demo_frames VALUES(?,?,?,?,?,?)",
                (self.site, self.run, self.count + 1, data, thumb(jpeg, 640), ""),
            )
        self.count += 1
        self.last_stamp = stamp
        moving = max(abs(pad[k]) for k in ("lx", "ly", "rx")) > 0.05
        self.ready_near = not moving and not pad["keys"] and track.still()
        if moving and not pad["keys"]:
            self.actions += 1
        self.good = now
        self.message = "同步采集中"

    def mark(self, label):
        if (
            label not in ("visible", "near", "passed", "other", "correction", "undo")
            or not self.count
        ):
            raise ValueError("请先取得同步画面")
        if label != "undo" and time.monotonic() - self.last_stamp > 0.5:
            raise ValueError("画面未同步，无法标记")
        if label == "undo" and self.last_label is None:
            raise ValueError("没有可撤销的标记")
        if label == "near" and not self.ready_near:
            raise ValueError("请松杆停稳，等画面和里程更新再标记已到附近")
        if label != "undo" and self.stops and self.count == self.stops[-1][0]:
            raise ValueError("该帧已有到达标记")
        if label == "near" and self.stops and self.actions == self.stops[-1][1]:
            raise ValueError("尚未记录下一站的动作")
        if len(self.stops) == len(self.goals) and label != "undo":
            raise ValueError("已到附近是本段终点。请结束保存，或撤销终点标记")
        idx = self.last_label if label == "undo" else self.count
        with self.db:
            self.db.execute(
                "UPDATE demo_frames SET label=? WHERE site=? AND run=? AND idx=?",
                ("" if label == "undo" else label, self.site, self.run, idx),
            )
            self.labels = self.db.execute(
                "SELECT count(*) FROM demo_frames WHERE site=? AND run=? AND label!=''",
                (self.site, self.run),
            ).fetchone()[0]
        self.last_label = None if label == "undo" else idx
        if label == "near":
            self.stops.append((idx, self.actions))
        elif label == "undo" and self.stops and self.stops[-1][0] == idx:
            self.stops.pop()
        self.label_name = label

    def end(self, message, complete=False):
        if not self.active:
            return
        self.active = False
        self.message = message
        if complete and not self.stops:
            self.message += " · 缺到达标记，未纳入训练"
        elif complete and len(self.stops) < len(self.goals):
            self.message += f" · 已标 {len(self.stops)}/{len(self.goals)} 站，未标终点的路段仅保留记录"
        elif complete and any(
            b[1] - a[1] < 8 for a, b in zip([(0, 0)] + self.stops, self.stops)
        ):
            self.message += " · 动作不足 8 帧的路段未纳入训练"
        if self.proc:
            from streams import terminate

            threading.Thread(target=terminate, args=(self.proc,), daemon=True).start()
            self.proc = None
        try:
            with self.db:
                self.db.execute(
                    "UPDATE demos SET state=? WHERE site=? AND run=?",
                    (
                        "complete" if complete and self.count else "interrupted",
                        self.site,
                        self.run,
                    ),
                )
        except sqlite3.Error:
            self.message = "保存失败，未纳入训练"

    def training(self):
        if self.job is None:
            return False
        if self.job.poll() is None:
            return True
        note = self.job.communicate()[0].strip()
        self.training_note = note or "训练未完成，请检查本机存储和模型"
        self.job = None
        return False

    def train(self, site, text):
        text = " → ".join(stations(text))
        path = self.db.execute("pragma database_list").fetchone()[2]
        if not text or not path:
            raise ValueError("请填写示范目标并使用本机数据库")
        if self.active or self.training():
            raise ValueError("请先结束采集或等待训练完成")
        self.job = subprocess.Popen(
            [
                sys.executable,
                "-B",
                Path(__file__).with_name("teach_train.py"),
                path,
                site,
                text,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )
        self.training_site = site
        self.training_goal = text
        self.training_note = "本机 CPU 离线训练中，请稍候"

    def close(self):
        self.end("控制台关闭")
        if self.training():
            from streams import terminate

            terminate(self.job)
            self.training()

    def snapshot(self, site):
        training = self.training()
        goals = []
        for goal, n, report in self.db.execute(
            """
            SELECT d.goal,COUNT(*),NULLIF(COALESCE(m.report,'') || COALESCE(a.report,''),'')
            FROM demo_catalog d LEFT JOIN demo_models m ON d.goal=m.goal AND d.site=m.site
            LEFT JOIN demo_arrival a ON d.site=a.site AND d.goal=a.goal
            WHERE d.site=? AND d.state='complete' GROUP BY d.goal ORDER BY MAX(started) DESC""",
            (site,),
        ):
            goals.append(dict(goal=goal, n=n, report=report))
        view = dict(
            active=False,
            training=training,
            goals=goals,
            training_goal=self.training_goal if self.training_site == site else None,
            result=self.training_note if self.training_site == site else "",
        )
        if self.site == site:
            view.update(
                active=self.active,
                run=self.run,
                count=self.count,
                dropped=self.dropped,
                labels=self.labels,
                actions=self.actions,
                stops=len(self.stops),
                total=len(self.goals),
                plan=" → ".join(self.goals),
                current_goal=self.goals[len(self.stops)]
                if len(self.stops) < len(self.goals)
                else "",
                all_marked=len(self.stops) == len(self.goals),
                leg_actions=self.actions - (self.stops[-1][1] if self.stops else 0),
                label_name=self.label_name,
                last_label=self.last_label,
                message=self.message,
                synced=self.active
                and self.count > 0
                and time.monotonic() - self.last_stamp < 0.5,
            )
        return view


if __name__ == "__main__":
    read(sys.argv[1])
