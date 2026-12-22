"""Offline OpenNavMap + CROSS CPU interoperability test on a read-only site."""

import json, math, sqlite3, sys, resource
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parent
DEPS = ROOT / ".runtime/research/v3"


def evaluate(db, site):
    from map_manager import MapManager
    from point_node import PointNode
    from utils.utils_shortest_path import dijk_shortest_path
    from cross.core.hypothesis import HypothesisManager
    from loguru import logger
    import torch, pypose as pp

    logger.disable("cross")

    def new():
        m = MapManager(DEPS)
        m.init_graphs(dict(covis={}, odom={}, trav={}))
        return m

    def edge(g, a, b, w):
        g.add_edge_directed(g.get_node(a), g.get_node(b), w)

    master = new()
    runs = {}
    for run, i, x, y, yaw in db.execute(
        "select run,id,x,y,yaw from route_frames where site=? order by id", (site,)
    ):
        runs.setdefault(run, []).append((i, x, y, yaw))
    for frames in runs.values():
        local = new()
        for i, x, y, yaw in frames:
            for g in local.graphs.values():
                g.add_node(
                    PointNode(
                        i,
                        0,
                        np.array([x, y, 0.0]),
                        np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]),
                    )
                )
        for a, b in zip(frames, frames[1:]):
            edge(local.odom, a[0], b[0], math.dist(a[1:3], b[1:3]))
        master.merge_graphs_from(local)
    tested = 0
    for a, b, length in db.execute(
        """SELECT first,last,distance FROM usable_passages p WHERE site=? AND NOT EXISTS
     (SELECT 1 FROM blocked b WHERE b.site=p.site AND b.a=p.a AND b.b=p.b)""",
        (site,),
    ):
        g = master.trav
        edge(g, a, b, length)
        cost, path = dijk_shortest_path(g, g.get_node(a), g.get_node(b))
        assert cost <= length + 1e-5 and path[-1].id == b
        tested += 1
    cases = 0
    for x, y, yaw, raw in db.execute(
        "SELECT x,y,yaw,pairs FROM map_registration WHERE site=?", (site,)
    ):
        pairs = json.loads(raw)
        offsets = []
        for a, b in pairs:
            if isinstance(a, int):
                if not all(master.covis.get_node(k) for k in (a, b)):
                    continue
                edge(master.covis, a, b, 1.0)
                a, b = (master.covis.get_node(k).trans[:2] for k in (a, b))
            offsets.append(
                [
                    b[0] - math.cos(yaw) * a[0] + math.sin(yaw) * a[1],
                    b[1] - math.sin(yaw) * a[0] - math.cos(yaw) * a[1],
                ]
            )
        if len(offsets) < 2:
            continue
        # Replay translation measurements with known rotation. Compete against a shifted
        # component. This measures filter integration, not end-to-end visual recall.
        h = HypothesisManager(SimpleNamespace(device="cpu"), 2)
        h.create_hypothesis_branch(1, 0)

        def means(u, v):
            return pp.SE3(
                torch.tensor(
                    [[u, v, 0, 0, 0, 0, 1], [u + 2, v, 0, 0, 0, 0, 1]],
                    dtype=torch.float32,
                )
            )

        h.dist = (means(x, y), pp.se3(torch.full((2, 6), 0.4)), torch.ones(2) / 2)
        for u, v in offsets:
            h.gmm_filtering(
                means(u, v),
                pp.se3(torch.full((2, 6), 0.25)),
                torch.tensor([0.85, 0.15]),
                torch.ones(2),
            )
        assert (
            torch.isfinite(h.dist[2]).all() and abs(h.dist[2].sum().item() - 1) < 1e-4
        )
        cases += 1
    counts = {
        k: sum(len(n.edges) for n in g.nodes.values()) for k, g in master.graphs.items()
    }
    assert cases and tested and all(counts.values())
    return dict(
        runs=len(runs),
        frames=master.odom.get_num_node(),
        edges=counts,
        paths=tested,
        cross_replays=cases,
        rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    )


if __name__ == "__main__":
    sys.path[:0] = [
        str(p)
        for p in [
            DEPS / "geo",
            DEPS / "OpenNavMap/python",
            DEPS / "litevloc/python",
            DEPS / "CROSS",
        ]
    ]
    sys.path.append(str(ROOT.parent / ".venv/lib/python3.11/site-packages"))
    with sqlite3.connect("file:.runtime/places.db?mode=ro", uri=True) as db:
        print(
            json.dumps(evaluate(db, sys.argv[1] if len(sys.argv) > 1 else "默认场地"))
        )
