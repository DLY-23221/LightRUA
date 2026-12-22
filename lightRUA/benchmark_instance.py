"""Sparse hand labels for two archived sequences, in pixels at width 384."""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import cv2

from instance import recover_refs, trace

CASES = {
    "08b03d3b": (
        (209, 89, 13, 16),
        {
            0: 215,
            6: 218,
            12: 184,
            18: 162,
            21: 164,
            22: 195,
            23: 205,
            24: 244,
            25: None,
            26: None,
            27: None,
            28: None,
            29: None,
            30: 282,
            31: 275,
            32: None,
            33: None,
            34: None,
        },
    ),
    "cf4fb4bc": ((195, 74, 18, 36), {0: 204, 6: 203, 12: 196, 18: 186}),
}


def replay(db, run, box, labels, offset=0):
    stamps = [
        e["stamp"]
        for (s,) in db.execute(
            "select data from run_events where substr(run,1,8)=? order by id", (run,)
        )
        if (e := json.loads(s))["kind"] == "prediction"
    ]
    frames = [
        (
            t,
            db.execute(
                "select jpeg from run_rgb where substr(run,1,8)=? and stamp=?", (run, t)
            ).fetchone()[0],
        )
        for t in stamps[offset : offset + max(labels) + 1]
    ]
    for checked in (False, True):
        start = time.perf_counter()
        result = trace(frames, box, check_flow=checked)
        track = result["track"]
        found = recover_refs(frames, track) if checked else []
        report = dict(
            recovered_indices=[
                i + offset for i, (t, _) in enumerate(frames) if t in found
            ],
            run=run,
            offset=offset,
            checked=checked,
            end=result["end"],
            frames=len(track),
            ms=round(1000 * (time.perf_counter() - start)),
            hit=0,
            miss=0,
            drift=0,
            occluded_output=0,
            occluded_abstain=0,
        )
        for i, expected in labels.items():
            if i == 0:
                continue
            if expected is None:
                key = "occluded_output" if i < len(track) else "occluded_abstain"
            elif i >= len(track):
                key = "miss"
            else:
                x, _, w, _ = track[i]["box"]
                key = "hit" if abs(x + w / 2 - expected) <= 20 else "drift"
            report[key] += 1
        yield report


if __name__ == "__main__":
    cv2.setNumThreads(2)
    path = Path(__file__).resolve().parent / ".runtime/places.db"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for run, (box, labels) in CASES.items():
            for result in replay(db, run, box, labels):
                print(json.dumps(result))

        # Separate manual re-seed on the other side of the 2 s recording gap.
        for result in replay(
            db, "cf4fb4bc", (194, 74, 18, 36), {0: 203, 6: 196, 12: 186}, offset=6
        ):
            print(json.dumps(result))
