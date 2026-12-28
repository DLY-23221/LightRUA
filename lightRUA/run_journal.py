"""Run-scoped event snapshots, live diagnostics and archive transactions.

The owner serializes record/flush with mission transitions. Nothing here keeps
a reference to a live controller, active Journey, odometer, or running worker.
"""

import time
from copy import deepcopy
from datetime import datetime

from navigation import landmark_goal
from planner import archive_thumb, image_layout, thumb


def recovery_text(run, steps):
    return f"恢复任务 {run} · " + " → ".join(s["goal"] for s in steps)


def checkpoint_data(run, journey):
    """Project only the remaining symbolic route, never pose-dependent actions."""
    j = journey
    steps = [s.copy() for s in j.steps[j.index :]]
    saved = j.saved.copy()
    if steps and steps[0]["kind"] == "face":
        home = steps[0].get("home", j.start)
        goal = f"重访原起点 · 地点 {home}"
        steps.insert(0, {"kind": "revisit", "goal": goal})
        saved[goal] = home
    for step in steps:
        step.pop("native_instruction", None)
        step.pop("dispatched", None)
        if step["kind"] == "face":
            step.setdefault("home", j.start)
            if step.get("initial") or landmark_goal(step["target"]) in saved:
                step.setdefault("source_run", run)
        elif step["kind"] == "return":
            step.update(kind="revisit", goal=f"重访原起点 · 地点 {j.start}")
            saved[step["goal"]] = j.start
    draft = recovery_text(run, steps)
    if (
        not steps
        or len(draft) > 500
        or any(s["kind"] not in ("go", "revisit", "face") for s in steps)
    ):
        draft = ""
    offset = len(steps) - len(j.steps)
    return deepcopy(
        {
            "completed": j.index,
            "remaining": steps,
            "visits": j.visits,
            "descriptions": j.descriptions,
            "bindings": {
                str(k + offset): v for k, v in j.bindings.items() if k >= j.index
            },
            "saved": saved,
            "last": j.last,
            "previous_place": j.previous_place,
            "draft": draft,
        }
    )


def prepare_frame(jpeg, review, archive):
    """Encode outside the live lock. Keep the frame and its metadata paired."""
    if review:
        size, detail_x = image_layout(*review)
        return thumb(jpeg, size), {
            "tool": review[0],
            "detail_x": detail_x,
            "full_size": size,
        }
    return archive_thumb(jpeg) if archive else None, None


_FIELDS = {
    "decision_prepared": ("prepared", "skill"),
    "goal_context": ("grounding", "summary"),
    "progress_review": ("progress", "state"),
    "dense_layer": ("alignment", "reason"),
    "dense_path": ("survey_cells", "new_cells"),
    "recovery_evidence": ("effect", "effect"),
    "experience_loaded": ("observations", "attempts"),
}


def diagnostics_delta(kind, data):
    """Only these small public values are projected onto the live display."""
    if kind in _FIELDS:
        field, source = _FIELDS[kind]
        return {field: data[source]}
    if kind == "front_brake":
        return {"recovery": "撤销当前动作 · 等待停稳"}
    if kind == "front_clear":
        return {"recovery": "停稳后连续测得近场恢复 · 获取新位姿"}
    if kind in ("front_deferred", "alignment_deferred"):
        return {"recovery": data["reason"]}
    if kind == "front_replan":
        if data.get("action") == "change_approach":
            return {"recovery": "原地反复制动，检查目标和其他观察位置"}
        angle = data.get("residual_deg")
        return {"recovery": f"重新规划 · 剩余转角 {angle:+g}°" if angle is not None else "从停车位置重新规划"}
    if kind == "recovery_switch":
        side = "左" if data["strategy"] == "scan_left" else "右"
        return {"recovery": f"原观察方向未取得进展 · 改向{side}侧观察"}
    if kind == "approach_switch":
        return {"recovery": "重选接近方式 · 保留当前目标"}
    if kind == "route_alignment":
        return {"recovery": f"剩余角差 {data['error_deg']}° · 本次改善 {data['gain_deg']:+g}°"}
    if kind == "route_recovery":
        return {"recovery": data["action"]}
    if kind == "endpoint_check" and "identity" in data:
        identity = {True: "已辨认原目标", False: "未辨认出原目标"}.get(
            data["identity"], "目标身份待核实"
        )
        distance = {
            "near": "位于附近",
            "distant": "仍有间隔",
            "absent": "未见原目标",
        }.get(data.get("distance"), "远近未定")
        return {"endpoint": f"{identity} · {distance}"}
    if kind == "endpoint_policy":
        return {
            "endpoint": (
                "停车观察 · 分别辨认目标与远近"
                if data["source"] == "semantic"
                else "停车核验 · 本地估距，云端核对身份"
            )
        }
    if kind == "instance_conflict":
        return {"instance_conflict": True}
    if kind in (
        "verified",
        "goal_interrupted",
        "execution_report",
        "execution_resolution",
        "orientation_verified",
    ):
        return {
            "verdict": "verified"
            if kind == "orientation_verified"
            else data.get("status", kind),
            "instance_node": data.get("instance_node"),
        }
    if kind == "candidate_evidence":
        return {"candidates": len(data["options"]), "conflicts": len(data["rejected"])}
    if kind == "progress_check":
        return {
            "progress": data["state"],
            "travel": data["travel_m"],
            "coverage": data.get("search_gate"),
            "coverage_window": data.get("coverage_window"),
            "overlap": data.get("overlap"),
            "distance": data.get("distance_m"),
            "range_evidence": data.get("range_evidence"),
        }
    if kind == "search_choice":
        return {"choice": {k: data[k] for k in ("source", "degrees")}}
    if kind == "background_hit":
        return {"prefetched": True}
    return {}


class RunJournal:
    def __init__(self, site, run, persistent):
        self.site, self.run = site, run
        self.persistent = persistent
        self.diagnostics = {}
        self.events = []
        self.images = []

    def snapshot(self):
        return deepcopy(self.diagnostics)

    def record(self, kind, step, data, owner=None, bindings=None):
        # Late results remain auditable, but must not inherit another goal's
        # binding or overwrite its live verdict.
        data = data.copy()
        current = owner is None or (owner.step == step and owner.run == self.run)
        if owner is not None and current:
            epoch = data.get("goal_epoch", data.get("epoch", owner.epoch))
            generation = data.get("goal_generation", owner.generation)
            data.setdefault("goal_epoch", epoch)
            current = epoch == owner.epoch and generation == owner.generation
            if current:
                data.setdefault("goal_generation", owner.generation)
                bound = (bindings or {}).get((step, owner.generation, owner.goal))
                if bound:
                    data.setdefault("memory_id", bound)
                if kind == "verified":
                    data["instance_node"] = data.get("node")
                elif owner.destination:
                    data.setdefault("instance_node", owner.destination)
        if current:
            if kind == "subgoal":
                self.diagnostics = {
                    "step": step,
                    "progress": "uncertain",
                    "goal": data["goal"],
                }
            else:
                self.diagnostics.update(deepcopy(diagnostics_delta(kind, data)))
        if self.persistent:
            self.events.append(
                {
                    "kind": kind,
                    "t": time.monotonic(),
                    "at": datetime.now()
                    .astimezone()
                    .isoformat(timespec="milliseconds"),
                    "step": step,
                    **deepcopy(data),
                }
            )

    def image(self, stamp, jpeg):
        if self.persistent and jpeg is not None:
            self.images.append((self.site, self.run, stamp, bytes(jpeg)))

    def flush(self, store):
        if not self.events and not self.images:
            return
        # Ingestion can enrich a verified event with its persisted object ID.
        # Keep the source batch intact until both tables have committed.
        events = deepcopy(self.events)
        images = tuple(self.images)
        store.append_events(self.site, self.run, events, images=images)
        del self.events[: len(events)]
        del self.images[: len(images)]
