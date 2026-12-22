"""Historical plan and checkpoint audit on a disposable database copy."""

import sqlite3
import tempfile
from pathlib import Path
import json, collections
from planner import Places, local_plan
from turns import compile_turns
from task_graph import graph


def audit(source, run):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "copy.db"
        src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        copy = sqlite3.connect(path)
        try:
            src.backup(copy)
        finally:
            copy.close()
            src.close()
        p = Places(path)
        try:
            (site,) = p.db.execute(
                "SELECT site FROM run_events WHERE run=? LIMIT 1", (run,)
            ).fetchone()
            events = p.events(site, run)
            before = p.store.summary(site)
            mission = p.recovery(site, run)
            dest = mission.destination()
            route = p.path(site, mission.previous_place, dest)
            timeline = compile_turns(events[0]["text"], local_plan(events[0]["text"]))
            plan = graph(type(mission)(timeline, None))
            if not dest or not route or route[-1] != dest:
                raise ValueError("No connected destination")
            if not any(row["reference"] is not None for row in plan):
                raise ValueError("missing step reference")
            report = dict(
                run=run,
                observed_api=collections.Counter(
                    e["tool"] for e in events if e["kind"] == "cloud"
                ),
                local_steps=[r["kind"] for r in plan],
                target=dest,
                bound_label=mission.descriptions.get(dest),
                path=[mission.previous_place, *route],
                prior_goals=len(mission.saved),
                instances=len(before["objects"]),
                visits=sum(o["visits"] for o in before["objects"]),
                experience=before["experience"],
            )
        finally:
            p.close()
        p = Places(path)
        try:
            assert before == p.store.summary(site)
            assert p.recovery(site, run).destination() == dest
        finally:
            p.close()
        return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=".runtime/places.db")
    parser.add_argument("--run", default="9ca68d94b4c74c229fa76730ffab8bd1")
    args = parser.parse_args()
    print(json.dumps(audit(args.db, args.run)))
