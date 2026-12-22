"""Compare archived return frames locally. No live inputs or motor commands."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from local_vision import Retriever
from replay_route import ROOT, evaluate, load_route, view_group

HERE = Path(__file__).resolve().parent


def review(run, through):
    ref, queries = load_route(ROOT / "places.db", run, through)
    if len(ref) > 40:
        raise ValueError("LoTIS 单段最多支持 40 张去程参照，请选择短路线")
    vision = Retriever()
    photos = [(i, f.jpeg) for i, f in enumerate(ref)]
    matches = [vision.rank(q.jpeg, photos)[0][0] for q in queries]
    if vision.session is None:
        raise ValueError("DINOv2 不可用，未生成对照")
    baseline = evaluate(ref, queries, matches)
    result = subprocess.run(
        [
            str(HERE.parent / ".venv/bin/python"),
            "-B",
            str(HERE / "replay_route.py"),
            "--run",
            run,
            "--through",
            str(through),
            "--lotis-json",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(
            os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4"
        ),
    )
    if result.returncode:
        raise ValueError("LoTIS 离线推理未完成，请检查本机模型和 LightNav 虚拟环境")
    projection = json.loads(result.stdout)
    visible = projection.pop("visible")
    frames = {}
    for q, a, b in zip(
        queries, baseline.pop("matches"), projection.pop("matches"), strict=True
    ):
        if a[0] != q.id or b[0] != q.id:
            raise ValueError("回放帧编号不匹配")
        frames[str(q.id)] = dict(
            view=view_group(ref, q), dino=a[1:], lotis=b[1:], points=visible[str(q.id)]
        )
    return dict(
        ids=[f.id for f in ref + queries],
        through=through,
        dino=baseline,
        lotis=projection,
        frames=frames,
    )


if __name__ == "__main__":
    from planner import Places

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--through", type=int, required=True)
    args = parser.parse_args()
    data = review(args.run, args.through)
    db = Places(ROOT / "places.db")
    try:
        site, run = db.db.execute(
            "SELECT site,run FROM route_frames WHERE id=?", (args.through,)
        ).fetchone()
        db.save_review(site, run, data)
        print(
            run[:8],
            json.dumps({k: data[k] for k in ("dino", "lotis")}, ensure_ascii=False),
        )
    finally:
        db.close()
