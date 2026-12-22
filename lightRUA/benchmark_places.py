"""Offline check on already stored thumbnails. Never connects to the robot or the cloud."""

import io
import sqlite3
import time
from pathlib import Path

import numpy as np
from PIL import Image

from local_vision import Retriever


def main():
    path = Path(__file__).parent / ".runtime/places.db"
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    rows = db.execute(
        "select id,jpeg from places where site=(select site from places group by site order by count(*) desc limit 1) order by id desc limit 64"
    ).fetchall()
    db.close()
    if len(rows) < 2:
        print("至少需要两张已保存的地点缩略图")
        return
    model = Retriever()
    elapsed = []
    correct = 0
    margins = []
    for node, pic in rows:
        with Image.open(io.BytesIO(pic)) as im:
            b = io.BytesIO()
            w, h = im.size
            im.crop((w * 0.025, h * 0.025, w * 0.975, h * 0.975)).save(
                b, "JPEG", quality=70
            )
        start = time.perf_counter()
        top = model.rank(b.getvalue(), rows)
        elapsed.append(round((time.perf_counter() - start) * 1000, 1))
        correct += node == top[0][0]
        margins.append(top[0][1] - top[1][1])
    print(
        model.backend,
        len(rows),
        "frames. Cold (ms)",
        elapsed[0],
        "warm median/p95 (ms)",
        np.percentile(elapsed[1:], [50, 95]),
        "crop hits",
        correct,
        "minimum margin",
        min(margins),
    )


if __name__ == "__main__":
    main()
