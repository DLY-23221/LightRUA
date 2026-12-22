"""Offline visual layer. Never feed monocular depth back into the route graph."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / ".runtime/models/depth-v2-small.onnx"


if not MODEL.exists():
    MODEL = MODEL.with_name("depth-v2-small-u8.onnx")


def calibrate(relative, inverse):
    """Robust affine fit from relative disparity to COLMAP inverse metres."""
    x, y = np.asarray(relative), np.asarray(inverse)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0.08) & (y < 3.0)
    x, y = x[ok], y[ok]
    if len(x) < 24 or np.ptp(x) < 1e-5 or np.ptp(y) < 0.1:
        return
    data = np.column_stack((x, y))
    center = np.median(data, axis=0)
    spread = np.percentile(data, 80, axis=0) - np.percentile(data, 20, axis=0)
    if spread[0] < 1e-5 or spread[1] < 0.045:
        return
    vx, vy, x0, y0 = cv2.fitLine(
        ((data - center) / spread).astype("f"), cv2.DIST_WELSCH, 0, 0.01, 0.01
    ).ravel()
    if abs(vx) < 1e-5:
        return
    a = vy / vx * spread[1] / spread[0]
    b = center[1] + y0 * spread[1] - a * (center[0] + x0 * spread[0])
    good = np.abs(a * x + b - y) < np.maximum(0.04, 0.17 * y)
    if a <= 0 or good.sum() < max(16, 0.6 * len(y)):
        return
    a, b = np.polyfit(x[good], y[good], 1)
    if a > 0 and np.median(np.abs((a * x + b) / y - 1)) < 0.16:
        return float(a), float(b)


def depth(session, bgr):
    # RGB ImageNet transform. Preserve the 16:9 image at a multiple of 14.
    image = cv2.resize(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (504, 280), interpolation=cv2.INTER_CUBIC
    )
    scaled = (image / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    result = session.run(
        None,
        {session.get_inputs()[0].name: scaled.transpose(2, 0, 1)[None].astype("f")},
    )[0]
    return cv2.resize(result.squeeze(), (384, 216), interpolation=cv2.INTER_LINEAR)


def fuse(views, cell=0.045):
    # One vote per voxel per exposure. Discard isolated surfaces.
    points, colors = [], []
    for xyz, rgb in views:
        key = np.floor(xyz / cell).astype(np.int32)
        _, idx = np.unique(key, axis=0, return_index=True)
        points.append(xyz[idx])
        colors.append(rgb[idx])
    xyz = np.concatenate(points)
    key = np.floor(xyz / cell).astype(np.int32)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)

    def mean(array):
        total = np.column_stack(
            [np.bincount(inverse.ravel(), weights=row) for row in array.T]
        )
        return (total / count[:, None])[count >= 2]

    return mean(xyz), np.rint(mean(np.concatenate(colors))).astype(np.uint8)


@dataclass
class SurfaceView:
    xyz: np.ndarray
    rgb: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    depth: np.ndarray


def fuse_component(camera, views, cell=0.045):
    """Only compare depths inside one registered COLMAP reconstruction."""
    xyz, colors = fuse([(v.xyz, v.rgb) for v in views], cell)
    # A repeated voxel is only a candidate. Require a second supporting
    # viewing ray with parallax. A foreground occluder cannot veto a point.
    first = np.full((2, len(xyz), 3), np.nan)
    confirmed = np.zeros((2, len(xyz)), dtype=bool)
    for view in views:
        rays = xyz - view.center
        local = rays @ view.rotation
        ids = np.flatnonzero((local[:, 2] > 0.32) & (local[:, 2] < 8))
        if not len(ids):
            continue
        uv = camera.img_from_cam(local[ids])
        h, w = view.depth.shape
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        ids = ids[inside]
        u, v = uv[inside].astype(int).T
        observed = view.depth[v, u]
        z = local[ids, 2]
        diff = observed - z
        for group, mask in enumerate(
            (
                np.abs(diff) <= np.maximum(cell * 1.5, 0.055 * z),
                diff > np.maximum(0.25, 0.20 * z),
            )
        ):
            selected = ids[mask & np.isfinite(observed)]
            if not len(selected):
                continue
            new = selected[np.isnan(first[group, selected, 0])]
            first[group, new] = view.center
            baseline = first[group, selected] - view.center
            axis = rays[selected]
            # Exclude pure rotation, adjacent captures and axial motion.
            separation = np.linalg.norm(
                np.cross(axis, baseline), axis=1
            ) / np.linalg.norm(axis, axis=1)
            confirmed[group, selected] |= separation >= 0.18
    keep = confirmed[0] & ~confirmed[1]
    return (
        xyz[keep],
        colors[keep],
        dict(
            candidates=len(xyz),
            weak=int((~confirmed[0]).sum()),
            contradicted=int((confirmed[0] & confirmed[1]).sum()),
        ),
    )


def ply(points, rgb):
    # Match the standard vertex-only binary PLY supported by Three.js.
    data = np.empty(len(points), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    data["xyz"] = points
    data["rgb"] = rgb
    header = f"""ply
format binary_little_endian 1.0
element vertex {len(data)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
    return header.encode("ascii") + data.tobytes()


def reconstruct_environment(models, root):
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    cfg.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(MODEL), sess_options=cfg, providers=["CPUExecutionProvider"]
    )
    parts = []
    totals = dict(views=0, candidates=0, weak=0, contradicted=0)
    for rec in models:
        views = component_views(rec, root, session)
        if len(views) < 2:
            continue
        xyz, rgb, counts = fuse_component(next(iter(rec.cameras.values())), views)
        parts.append((xyz, rgb))
        totals["views"] += len(views)
        for name, n in counts.items():
            totals[name] += n
    if totals["views"] < 3:
        raise ValueError("可定标的独立视角不足")
    points, colors = (np.concatenate(chunk) for chunk in zip(*parts))
    if len(points) < 800:
        raise ValueError("重复观测的表面不足")
    return ply(points, colors), dict(
        **totals,
        fusion="parallax-v2",
        vertices=len(points),
        voxel_m=0.045,
        model=MODEL.name,
    )


def component_views(rec, root, session):
    camera = next(iter(rec.cameras.values()))
    y, x = np.mgrid[4:212, 6:279]
    pixels = np.column_stack((x.ravel(), y.ravel()))
    rays = camera.cam_from_img(pixels + 0.5)
    rays = np.column_stack((rays, np.ones(len(rays))))
    keep = np.isfinite(rays).all(axis=1) & (np.linalg.norm(rays, axis=1) < 2.35)
    frames = sorted(
        (im for im in rec.images.values() if im.has_pose), key=lambda im: im.name
    )
    views = []
    used = []
    for idx in np.linspace(0, len(frames) - 1, min(52, len(frames)), dtype=int):
        image = frames[idx]
        transform = image.cam_from_world()
        wc = transform.inverse()
        center = wc.translation
        forward = wc.rotation.matrix()[:, 2]
        if any(
            np.linalg.norm(center - p) < 0.09 and forward @ axis > 0.995
            for p, axis in used
        ):
            continue
        obs = []
        for q in image.points2D:
            if not q.has_point3D():
                continue
            pt = rec.points3D[q.point3D_id]
            if pt.error > 2 or pt.track.length() < 3:
                continue
            u, v = q.xy.astype(int)
            z = (transform * pt.xyz)[2]
            if 5 <= u < 279 and 3 <= v < 212 and z > 0.3:
                obs.append((u, v, 1 / z))
        if len(obs) < 24:
            continue
        frame = cv2.imread(str(root / "images" / image.name))
        relative = depth(session, frame)
        fit = calibrate([relative[v, u] for u, v, _ in obs], [d for _, _, d in obs])
        if fit is None:
            continue
        disp = fit[0] * relative + fit[1]
        z = 1 / np.maximum(disp, 0.02)
        # Omit depth discontinuities instead of joining foreground to background.
        kernel = np.ones((3, 3), np.uint8)
        smooth = (cv2.dilate(z, kernel) - cv2.erode(z, kernel)) < 0.15 * z
        valid = keep & smooth[y, x].ravel()
        distance = z[y, x].ravel()
        valid &= (distance > 0.32) & (distance < 8)
        xyz = (rays[valid] * distance[valid, None]) @ wc.rotation.matrix().T + center
        rgb = frame[y, x, ::-1].reshape(-1, 3)[valid]
        band = (xyz[:, 2] > -1.2) & (xyz[:, 2] < 2.05)
        measured = np.full(z.shape, np.nan, dtype="f")
        measured[y.ravel()[valid], x.ravel()[valid]] = distance[valid]
        views.append(
            SurfaceView(
                xyz[band], rgb[band], center.copy(), wc.rotation.matrix(), measured
            )
        )
        used.append((center, forward))
    return views
