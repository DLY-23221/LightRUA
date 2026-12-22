"""Read one field run without loading the server, sensors or model."""

import argparse
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

from turns import missing_final_heading

TARGETS = dict(
    straight=95, turn=95, three=85, return_single=90, return_multi=80, revisit=80
)


def summarize(reports):
    """Group only comparable trials. Unlabelled cases prevent a pass."""
    groups = defaultdict(list)
    seen = set()
    for case in reports:
        if case["run"] in seen:
            raise ValueError("重复任务编号 " + case["run"])
        seen.add(case["run"])
        groups[
            case["site"], case.get("task", "unknown"), case.get("setting", "unknown")
        ].append(case)
    output = []
    for (site, task, setting), cases in sorted(groups.items()):
        target = TARGETS.get(task)
        total = len(cases)
        success = sum(
            c["finished"]
            and c["outcome"] == "success"
            and c["interventions"] == 0
            and not c.get("collision")
            for c in cases
        )
        unknown = sum(
            c["outcome"] == "unknown"
            or not c["finished"]
            or (c["outcome"] == "success" and c["interventions"] is None)
            for c in cases
        )
        ready = bool(
            total >= 20
            and target
            and setting != "unknown"
            and not unknown
            and all(
                c.get("collision") is not None
                for c in cases
                if c["outcome"] == "success"
            )
        )
        distances = [
            c["odom_m"]
            for c in cases
            if c["odom_m"] is not None
            and not c["missing_trials"]
            and not c["unlinked_requests"]
        ]
        excess = [
            round(c["odom_m"] - c["reference_m"], 3)
            for c in cases
            if c.get("reference_m")
            and c["odom_m"] is not None
            and not c["missing_trials"]
            and not c["unlinked_requests"]
        ]
        verified = [
            c
            for c in cases
            if c["finished"] and c["outcome"] in ("failed", "aborted", "success")
        ]
        output.append(
            dict(
                excess_median_m=median(excess) if excess else None,
                comparable_routes=len(excess),
                false_completion_rate=sum(
                    c.get("reported_completed", False) and c["outcome"] != "success"
                    for c in verified
                )
                / len(verified)
                if verified
                else None,
                site=site,
                task=task,
                setting=setting,
                success=success,
                total=total,
                unknown=unknown,
                false_completions=sum(
                    c.get("reported_completed", False)
                    and c["outcome"] in ("failed", "aborted")
                    for c in cases
                ),
                collisions=sum(c.get("collision") is True for c in cases),
                missing_collision_labels=sum(c.get("collision") is None for c in cases),
                takeovers=sum(c["interventions"] or 0 for c in cases),
                missing_takeover_labels=sum(c["interventions"] is None for c in cases),
                odom_median_m=median(distances) if distances else None,
                complete_odometry=len(distances),
                foreground_api_median_ms=median(c["foreground_api_ms"] for c in cases),
                target_percent=target,
                ready=ready,
                passed=success * 100 >= target * total if ready else None,
            )
        )
    return output


def export(
    root,
    prefix,
    dest=None,
    *,
    outcome="unknown",
    interventions=None,
    note="",
    task="unknown",
    setting="unknown",
):
    if not re.fullmatch("[a-f0-9]{8,32}", prefix):
        raise ValueError("请输入至少八位任务编号")
    uri = (root / "places.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        rows = db.execute(
            "SELECT DISTINCT site,run FROM run_events WHERE run LIKE ?", (prefix + "%",)
        ).fetchall()
        if len(rows) != 1:
            raise ValueError("没有找到唯一的实机事件记录")
        site, run = rows[0]
        events = [
            json.loads(row[0])
            for row in db.execute(
                "SELECT data FROM run_events WHERE site=? AND run=? ORDER BY id",
                rows[0],
            )
        ]
        tables = {
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        labels = {}
        if "assessments" in tables:
            row = db.execute(
                "SELECT data FROM assessments WHERE site=? AND run=?", rows[0]
            ).fetchone()
            if row:
                labels = json.loads(row[0])
        if outcome == "unknown":
            outcome = labels.get("outcome", outcome)
        if setting == "unknown":
            setting = labels.get("setting", setting)
        if task == "unknown":
            task = labels.get("task", task)
        if interventions is None:
            interventions = labels.get("interventions")
        note = note or labels.get("note", "")
        frames = []
        if dest:
            dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        for fid, x, y, yaw, kind, node, created, photo in db.execute(
            "SELECT id,x,y,yaw,event,node,created,jpeg FROM route_frames WHERE site=? AND run=? ORDER BY id",
            rows[0],
        ):
            name = f"rgb-{fid}.jpg"
            frames.append(
                dict(
                    id=fid,
                    x=x,
                    y=y,
                    yaw=yaw,
                    event=kind,
                    node=node,
                    created=created,
                    file=name,
                )
            )
            if dest:
                (dest / name).write_bytes(photo)
        observations = []
        commands = defaultdict(list)
        for e in events:
            if e["kind"] == "request" and "frame" in e:
                commands[e["frame"]].append(e)
        for i, e in enumerate((e for e in events if e["kind"] == "prediction"), 1):
            stamp = e.get("stamp")
            photo = (
                db.execute(
                    "SELECT jpeg FROM run_rgb WHERE site=? AND run=? AND stamp=?",
                    (site, run, stamp),
                ).fetchone()
                if "run_rgb" in tables
                else None
            )
            name = f"observation-{i}.jpg" if photo else None
            if photo and dest:
                (dest / name).write_bytes(photo[0])
            observations.append(
                dict(
                    index=i,
                    file=name,
                    stamp=stamp,
                    step=e.get("step"),
                    requests=commands[stamp],
                    prediction=e.get("prediction"),
                )
            )
        sequence = []
        if "run_rgb" in tables:
            by_stamp = {o["stamp"]: o["file"] for o in observations if o["file"]}
            for stamp, jpeg in db.execute(
                "SELECT stamp,jpeg FROM run_rgb WHERE site=? AND run=? ORDER BY stamp",
                rows[0],
            ):
                name = by_stamp.get(stamp)
                if not name:
                    name = f"input-{len(sequence) + 1}.jpg"
                    if dest:
                        (dest / name).write_bytes(jpeg)
                sequence.append(
                    dict(stamp=stamp, file=name, prediction=stamp in by_stamp)
                )
    ids = dict.fromkeys(
        e.get("trial") for e in events if e["kind"] == "request" and e.get("trial")
    )
    missing = []
    distance = 0
    sample_count = 0
    for key in ids:
        if not re.fullmatch("[a-f0-9]{32}", key):
            missing.append(key)
            continue
        try:
            trial = json.loads((root / "trials" / (key + ".json")).read_text())
            if (
                trial["id"] != key
                or not trial["samples"]
                or any(cmd.get("run") != run for cmd in trial.get("nav_commands", []))
            ):
                raise ValueError
            samples = trial["samples"]
            distance += sum(
                math.hypot(b["x"] - a["x"], b["y"] - a["y"])
                for a, b in zip(samples, samples[1:])
            )
            sample_count += len(samples)
        except (KeyError, TypeError, OSError, ValueError):
            missing.append(key)
            continue
        if dest:
            (dest / f"trial-{key}.json").write_text(
                json.dumps(trial, ensure_ascii=False)
            )
    counts = Counter(e["kind"] for e in events)
    report = dict(
        site=site,
        task=task,
        setting=setting,
        run=run,
        events=counts,
        keyframes=len(frames),
        date=events[0].get("at", "")[:10],
        images=sum(bool(o["file"]) for o in observations),
        reference_m=labels.get("reference_m"),
        sequence_frames=len(sequence),
        corrections=labels.get("corrections", []),
        controller_updates=sum(
            bool(e.get("controller")) for e in events if e["kind"] == "request"
        ),
        unmatched_cloud_calls=sorted(
            {e["call_id"] for e in events if e["kind"] == "cloud_start"}
            - {
                e["call_id"]
                for e in events
                if e["kind"] in ("cloud", "cloud_cancel") and "call_id" in e
            }
        ),
        lotis_observations=counts["fusion"],
        lotis_adopted=sum(
            bool(e["result"].get("side")) for e in events if e["kind"] == "fusion"
        ),
        missing_final_heading=missing_final_heading(events),
        reported_completed=events[-1]
        .get("message", "")
        .startswith(("各段已完成", "各段已通过")),
        samples=sample_count,
        odom_m=round(distance, 3) if sample_count else None,
        missing_trials=missing,
        unlinked_requests=sum(
            e["kind"] == "request" and not e.get("trial") for e in events
        ),
        foreground_api_ms=sum(
            e["ms"]
            for e in events
            if e["kind"] == "cloud" and e.get("tool") != "review"
        ),
        finished=events[-1]["kind"] == "finish",
        outcome=outcome,
        collision=labels.get("collision"),
        interventions=interventions,
        note=note,
    )
    if dest:
        for name, data in [
            ("events", events),
            ("frames", frames),
            ("observations", observations),
            ("sequence", sequence),
        ]:
            with (dest / (name + ".jsonl")).open("w") as f:
                for row in data:
                    print(json.dumps(row, ensure_ascii=False), file=f)
        (dest / "manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="默认只统计。--out 导出到新的私有目录，包含现场图片。"
    )
    parser.add_argument("run", nargs="?")
    parser.add_argument("--summary", type=Path, help="汇总目录下所有 manifest.json")
    parser.add_argument(
        "--task", choices=[*TARGETS, "tracking", "explore", "door"], default="unknown"
    )
    parser.add_argument(
        "--setting", choices=["same", "different", "novel"], default="unknown"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--outcome",
        choices=("unknown", "success", "failed", "aborted"),
        default="unknown",
    )
    parser.add_argument("--interventions", type=int)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if args.summary:
        if args.run or args.out:
            parser.error("汇总与单次导出请分开执行")
        print(
            json.dumps(
                summarize(
                    json.loads(p.read_text())
                    for p in args.summary.rglob("manifest.json")
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        raise SystemExit
    if not args.run:
        parser.error("需要实机任务编号")
    if args.interventions is not None and args.interventions < 0:
        parser.error("接管次数不能是负数")
    report = export(
        Path(__file__).resolve().parent / ".runtime",
        args.run,
        args.out,
        task=args.task,
        setting=args.setting,
        outcome=args.outcome,
        interventions=args.interventions,
        note=args.note,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
