"""Immutable metric prior from the installed survey. No display interpolation or demonstrations."""

import hashlib
import math

import cv2
import numpy as np

from atlas import Transform
from import_site_scan import PLY
from route_grid import Costmap


def align(rows, pose):
    """Estimate odometry -> survey from a short, consistent suffix of actual PnP fixes."""
    from site_scan import anchor

    rows = rows[-9:]
    valid = []
    for i, (frame, x, y, yaw, fix) in enumerate(rows):
        if (
            fix
            and len(fix) == 4
            and fix[3] >= 16
            and np.isfinite([x, y, yaw, *fix]).all()
        ):
            valid.append((i, frame, (x, y, yaw, fix)))
    if len({r[1] for r in valid}) < 3:
        return None, "few_fixes"
    i, _, last = valid[-1]
    if (
        len(rows) - 1 - i > 1
        or math.dist(last[:2], (pose.x, pose.y)) > 1.2
        or abs(math.remainder(last[2] - pose.yaw, math.tau)) > 0.8
    ):
        return None, "stale"
    t = anchor(last)
    group = []
    distinct = set()
    for _, frame, r in reversed(valid):
        if (
            math.dist(t.point(*r[:2]), r[3][:2]) > 0.3
            or abs(math.remainder(t.yaw - anchor(r).yaw, math.tau)) > 0.08
        ):
            break
        if frame not in distinct:
            group.append(r)
            distinct.add(frame)
    if len(group) < 3 or max(math.dist(last[:2], r[:2]) for r in group) < 0.55:
        return None, "inconsistent"
    yaw = t.yaw + float(
        np.median([math.remainder(anchor(r).yaw - t.yaw, math.tau) for r in group])
    )
    offsets = [np.subtract(r[3][:2], Transform(yaw=yaw).point(*r[:2])) for r in group]
    fit = Transform(*map(float, np.median(offsets, axis=0)), float(yaw))
    if max(math.dist(fit.point(*r[:2]), r[3][:2]) for r in group) > 0.24:
        return None, "residual"
    return fit, "registered"


class Survey:
    @classmethod
    def load(cls, root, info):
        ply = root / "room.ply"
        with ply.open("rb") as f:
            header = f.read(1024).split(b"end_header\n", 1)[0] + b"end_header\n"
            f.seek(0)
            digest = hashlib.file_digest(f, "sha256").hexdigest()[:20]
        if (
            digest != info["revision"]
            or not header.startswith(b"ply\nformat binary_little_endian 1.0")
            or ply.stat().st_size != len(header) + info["count"] * PLY.itemsize
        ):
            raise ValueError("survey revision mismatch")
        data = np.memmap(ply, dtype=PLY, mode="r", offset=len(header))
        return cls(data["xyz"], digest)

    def __init__(self, xyz, revision):
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("bad survey")
        self.revision = revision
        res = Costmap.resolution
        self.origin = np.floor(xyz[:, :2].min(0) / res) * res
        w, h = (np.ceil((xyz[:, :2].max(0) - self.origin) / res) + 1).astype(int)
        if min(w, h) <= 0 or max(w, h) > 1500:
            raise ValueError("survey extent")
        # Camera-relative Z. Estimate the dominant horizontal slab; do not fill holes.
        counts, edges = np.histogram(xyz[:, 2], bins=50, range=(-0.82, -0.32))
        if counts.max() < 80:
            raise ValueError("ground not supported")
        self.level = round(float(edges[counts.argmax()] + 0.005), 3)
        ground = np.zeros((h, w), np.int32)
        blocks = np.zeros_like(ground)
        for i in range(0, len(xyz), 150000):
            chunk = xyz[i : i + 150000]
            x, y = np.rint((chunk[:, :2] - self.origin) / res).astype(int).T
            dz = chunk[:, 2] - self.level
            for image, mask in [
                (ground, abs(dz) < 0.065),
                (blocks, (dz > 0.12) & (dz < 1.1)),
            ]:
                image += (
                    np.bincount(y[mask] * w + x[mask], minlength=w * h)
                    .reshape(h, w)
                    .astype(np.int32)
                )
        supported = np.pad((ground >= 3).astype(np.uint8), 1)
        dist = cv2.distanceTransform(supported, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
            1:-1, 1:-1
        ]
        self.block = cv2.dilate(
            (blocks > 0).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        )
        self.floor = ((dist > 5) & (self.block == 0)).astype(np.uint8)
        self.floor.flags.writeable = self.block.flags.writeable = False

    def sectors(self, transform, pose):
        """Front, left and right rays in the inflated map for view selection."""
        x, y = transform.point(pose.x, pose.y)
        h, w = self.floor.shape

        def sample(offset):
            angle = transform.yaw + pose.yaw + math.radians(offset)
            dx, dy = math.cos(angle), math.sin(angle)
            supported = True
            for i in range(13):
                a = round(
                    (x - self.origin[0] + i * Costmap.resolution * dx)
                    / Costmap.resolution
                )
                b = round(
                    (y - self.origin[1] + i * Costmap.resolution * dy)
                    / Costmap.resolution
                )
                if not (0 <= a < w and 0 <= b < h):
                    return "unknown"
                if self.block[b, a]:
                    return "blocked" if i >= 3 else "unknown"
                if not self.floor[b, a]:
                    supported = False
            return "floor" if supported else "unknown"

        return tuple(sample(angle) for angle in (0, 35, -35))

    def attach(self, grid, t, revision):
        grid.detach_survey()
        if revision != self.revision:
            return dict(reason="version")
        y, x = np.indices(grid.floor.shape)
        u, v = t.point(
            grid.origin[0] + x * grid.resolution, grid.origin[1] + y * grid.resolution
        )
        x = np.rint((u - self.origin[0]) / grid.resolution).astype(int)
        y = np.rint((v - self.origin[1]) / grid.resolution).astype(int)
        h, w = self.floor.shape
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        if not inside.any():
            return dict(reason="outside")
        floor = np.zeros_like(grid.floor)
        block = np.zeros_like(grid.floor)
        floor[inside] = self.floor[y[inside], x[inside]]
        block[inside] = self.block[y[inside], x[inside]]
        grid.attach_survey(floor, block, revision, t)
        return dict(
            reason="loaded",
            revision=revision,
            transform=vars(t),
            floor=int(floor.sum()),
            obstacles=int(block.sum()),
            added=int(grid.extra.sum()),
        )
