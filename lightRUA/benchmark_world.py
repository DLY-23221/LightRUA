"""CPU evaluation over a repeatable sample, excluding model load from latency."""

import time, sqlite3, json
import numpy as np
import vocabulary


def run():
    db = sqlite3.connect("file:.runtime/places.db?mode=ro", uri=True)
    model = vocabulary.detector()
    frames = list(
        db.execute(
            "SELECT id,jpeg FROM route_frames WHERE run=(SELECT run FROM route_frames ORDER BY id DESC LIMIT 1) AND jpeg IS NOT NULL ORDER BY id"
        )
    )
    elapsed = []
    hits = []
    for i, jpeg in frames:
        start = time.monotonic()
        rows = model.detect(jpeg)
        elapsed.append(1000 * (time.monotonic() - start))
        hits.append([i, [x for x in rows if x["score"] >= 0.25]])
    print(
        json.dumps(
            dict(
                n=len(frames),
                p50_ms=int(np.median(elapsed[1:])),
                p95_ms=int(np.percentile(elapsed[1:], 95)),
                frames_with_detections=sum(bool(x[1]) for x in hits),
                hits=hits,
            )
        )
    )


if __name__ == "__main__":
    run()
