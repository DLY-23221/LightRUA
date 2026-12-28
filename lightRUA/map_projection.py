"""Read-only projection for the spatial console, independent of Live and Run."""

import math
from copy import deepcopy
from dataclasses import dataclass, field

from route_grid import GridGuide, preview
from trail import HomeGuide, Pose


@dataclass
class NavigationLayer:
    robot: list | None = None
    plan: list = field(default_factory=list)
    kind: str = ""
    itinerary: list = field(default_factory=list)
    costs: dict | None = None

    @classmethod
    def capture(cls, track, trail, prediction, grid, itinerary, now):
        """Copy navigation values under the caller's lock. Never retain a guide."""
        layer = cls()
        if trail.generation != track.generation:
            return layer
        if grid:
            layer.costs = deepcopy(grid.overlay())
        if not track.rows or not track.view(now)["fresh"]:
            return layer
        pose = Pose.from_row(track.rows[-1])
        layer.robot = [pose.x, pose.y, pose.yaw]
        guide = trail.active
        if guide:
            layer.plan = [layer.robot[:2]] + [
                [m.pose.x, m.pose.y] for m in guide.path[guide.cursor :]
            ]
            if isinstance(guide, HomeGuide):
                layer.kind = "起点方位 · LightNav 自主返程"
            elif isinstance(guide, GridGuide):
                layer.kind = "栅格 A* 引导"
            else:
                layer.kind = "路线引导"
            return layer
        layer.itinerary = list(itinerary)
        if not prediction or prediction["expiry"] <= now:
            return layer
        start = prediction.get("origin")
        if start:
            a, b = math.cos(start.yaw), math.sin(start.yaw)
            layer.plan = [[start.x, start.y]] + [
                [start.x + a * x - b * y, start.y + b * x + a * y]
                for x, y, _ in prediction["pred"].get("waypoints") or []
            ]
            layer.kind = "LightNav 预测"
        return layer

    def apply(self, data):
        plan, kind = self.plan, self.kind
        if self.itinerary and not plan:
            plan = []
            for a, b in zip(self.itinerary, self.itinerary[1:]):
                edge = next(
                    (e for e in data["paths"] if (e["a"], e["b"]) == (a, b)), None
                )
                if not edge:
                    break
                plan.extend(edge["points"])
                kind = "已知通路规划"
        data.update(
            robot=self.robot,
            plan=plan,
            plan_kind=kind,
            itinerary=self.itinerary,
            costmap=self.costs,
        )


class MapProjection:
    """One cache per store. A caller can decorate or serialize its own copy."""

    def __init__(self, store):
        self.store = store
        self._key = self._data = None

    def read(self, site, selected, layer=None):
        active = layer is not None
        key = (site, selected, self.store.db.total_changes, active)
        if key != self._key:
            data = self.store.spatial.snapshot(site, selected)
            data.update(active=active, itinerary=[], costmap=None)
            if not active:
                data["costmap"] = preview(
                    self.store.db, site, data["run"], data["track"]
                )
            self._key, self._data = key, data
        view = deepcopy(self._data)
        if layer:
            layer.apply(view)
        return view
