"""Counterfactual survey routing on recorded camera frames. No live DB writes."""

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from dense_nav import Survey, align
from route_grid import Costmap, shortcut_decision
from site_scan import ScanLocator
from trail import Pose


def evaluate(layer, rows):
    report = Counter(frames=len(rows), fixes=sum(bool(r[-1]) for r in rows))
    for i, row in enumerate(rows):
        pose = Pose(*row[1:4])
        t, why = align(rows[: i + 1], pose)
        report[why] += 1
        if not t:
            continue
        points = [r[1:3] for r in rows[: i + 1]]
        grid = Costmap(points)
        grid.add_track(points)
        grid_path = grid.plan(points[-1], points[0])
        layer.attach(grid, t, layer.revision)
        path = grid.plan(points[-1], points[0])

        def length(p):
            return sum(map(math.dist, p, p[1:])) if p else None

        reason = shortcut_decision(
            length(grid_path),
            length(path),
            grid.permits(pose),
            grid.permits(Pose(*rows[0][1:4])),
            baseline_clear=not grid_path
            or all(
                grid.visible(a, b, grid.free(), None)
                for a, b in zip(grid_path, grid_path[1:])
            ),
        )
        report["decision_" + reason] += 1
        if grid_path:
            report["baseline_plans"] += 1
        if path:
            report["planned"] += 1
            report["via_survey"] += int(bool(grid.survey_cells(path)))
        if path and grid_path:
            report["paired_plans"] += 1
            saving = sum(map(math.dist, grid_path, grid_path[1:])) - sum(
                map(math.dist, path, path[1:])
            )
            bucket = (
                "shorter" if saving > 0.1 else "longer" if saving < -0.1 else "similar"
            )
            report[bucket] += 1
        if grid_path and not path:
            report["lost_plans"] += 1
        if path and not grid_path:
            report["new_plans"] += 1
    for k in (
        "shorter",
        "longer",
        "similar",
        "paired_plans",
        "lost_plans",
        "new_plans",
    ):
        report.setdefault(k, 0)
    return dict(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", nargs="+")
    p.add_argument("--db", type=Path, default=Path(".runtime/places.db"))
    args = p.parse_args()
    root = args.db.parent / "site-scan"
    info = json.loads((root / "manifest.json").read_text())
    layer = Survey.load(root, info)
    locator = ScanLocator(root / "localize.npz")
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for prefix in args.prefix:
            runs = db.execute(
                "SELECT DISTINCT run FROM route_frames WHERE site=? AND substr(run,1,?)=?",
                (info["site"], len(prefix), prefix),
            ).fetchall()
            if len(runs) != 1:
                raise ValueError("unique run prefix required")
            rows = []
            for i, x, y, a, img in db.execute(
                "SELECT id,x,y,yaw,jpeg FROM route_frames WHERE site=? AND run=? ORDER BY id",
                (info["site"], runs[0][0]),
            ):
                hit = locator.fix(img) if img else None
                rows.append((i, x, y, a, hit[0] if hit else None))
            print(
                json.dumps(
                    dict(run=prefix, revision=layer.revision, **evaluate(layer, rows))
                )
            )


if __name__ == "__main__":
    main()
