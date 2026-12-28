"""CPU COLMAP 2D-3D localization for archived and live monocular images."""

import math
import threading
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from atlas import fit
from odometry import wrap

_local = threading.local()


def extractor():
    import pycolmap as p

    if not hasattr(_local, "sift"):
        _local.sift = p.FeatureExtractor.create(device=p.Device.cpu)
    return _local.sift


def query_features(jpeg, width=384):
    import pycolmap as p

    image = Image.open(BytesIO(jpeg)).convert("L").resize((width, width * 9 // 16))
    keys, d = extractor().extract(p.Bitmap.from_array(np.asarray(image)))
    keep = [i for i, k in enumerate(keys) if k.x < 280 * width / 384]
    return np.array([[keys[i].x, keys[i].y] for i in keep]).reshape(-1, 2) * (
        384 / width
    ), d.data[keep].astype(np.float32)


@lru_cache(maxsize=3)
def decode_index(index):
    with np.load(BytesIO(index), allow_pickle=False) as data:
        desc, xyz = data["features"], data["xyz"]
        cameras = data["cameras"] if "cameras" in data else [data["params"]]
        counts = data["counts"] if "counts" in data else [len(xyz)]
    return desc, xyz, cameras, counts


def locate(index, query):
    import pycolmap as p

    xy, d = query
    if len(xy) < 12:
        return
    desc, xyz, cameras, counts = decode_index(index)
    fixes = []
    start = 0
    for params, n in zip(cameras, counts, strict=True):
        camera = p.Camera(model="SIMPLE_RADIAL", width=384, height=216, params=params)
        hit = locate_component(
            camera, xy, d, desc[start : start + n], xyz[start : start + n]
        )
        start += n
        if hit:
            fixes.append(hit)
    if not fixes:
        # Only pay for the RootSIFT fallback after a full native miss.
        # Keep the same geometric verification, never choose between conflicts.
        start = 0
        root_query = root_sift(d)
        for params, n in zip(cameras, counts, strict=True):
            camera = p.Camera(
                model="SIMPLE_RADIAL", width=384, height=216, params=params
            )
            hit = locate_component(
                camera,
                xy,
                root_query,
                root_sift(desc[start : start + n]),
                xyz[start : start + n],
            )
            if hit:
                fixes.append(hit)
            start += n
    return consistent_fix(fixes)


def root_sift(d):
    return np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1e-9))


def consistent_fix(fixes):
    if not fixes:
        return
    best = max(fixes, key=lambda hit: hit["inliers"])
    for hit in fixes:
        if math.hypot(hit["x"] - best["x"], hit["y"] - best["y"]) > 0.45 or abs(
            wrap(hit["yaw"] - best["yaw"])
        ) > math.radians(18):
            return
    return best


def locate_component(camera, xy, d, desc, xyz):
    import pycolmap as p

    neighbors = cv2.BFMatcher().knnMatch(d, desc, k=2)
    matches = {}
    for a, b in sorted(neighbors, key=lambda pair: pair[0].distance):
        if a.distance < 0.80 * b.distance:
            matches.setdefault(a.trainIdx, a.queryIdx)
    if len(matches) < 12:
        return
    x = xy[list(matches.values())]
    y = xyz[list(matches)]
    options = p.AbsolutePoseEstimationOptions()
    options.ransac.random_seed = 0
    options.ransac.max_error = 3
    options.ransac.max_num_trials = 1500
    result = p.estimate_and_refine_absolute_pose(x, y, camera, options)
    if not result or result["num_inliers"] < max(12, len(x) * 0.5):
        return
    mask = result["inlier_mask"]
    if min(np.ptp(x[mask], axis=0)) < 45:
        return
    camera_pose = result["cam_from_world"].inverse()
    pos = camera_pose.translation
    axis = camera_pose.rotation.matrix()[:, 2]
    if not np.isfinite(pos).all() or abs(pos[2]) > 0.5 or abs(axis[2]) > 0.6:
        return
    return dict(
        x=float(pos[0]),
        y=float(pos[1]),
        yaw=math.atan2(axis[1], axis[0]),
        inliers=int(result["num_inliers"]),
        matches=len(matches),
    )


def registration(samples):
    # A single PnP pose is diagnostic only. Require independent baselines
    # and agreement of the camera forward axis with chassis motion.
    if len(samples) < 2:
        return
    pairs = [((p["x"], p["y"]), (x, y)) for p, x, y, a in samples]
    transform = fit(pairs)
    if transform and all(
        math.dist(transform.point(p["x"], p["y"]), (x, y)) <= 0.45
        and abs(wrap(p["yaw"] + transform.yaw - a)) < math.radians(18)
        for p, x, y, a in samples
    ):
        return transform, pairs


def track_registration(samples):
    """Chronological (visual fix or None, x, y, yaw) in one odometry epoch."""
    if not samples:
        return
    gap = 0
    distance = 0.0
    for i in reversed(range(len(samples))):
        if samples[i][0] is not None:
            break
        gap += 1
        if i == 0 or gap > 3:
            return
        step = math.dist(samples[i - 1][1:3], samples[i][1:3])
        distance += step
        if step > 1.4 or distance > 2.0:
            return
    fixes = []
    missing = 0
    for i in reversed(range(len(samples))):
        if samples[i][0] is None:
            missing += 1
            if missing > 3:
                break
        else:
            missing = 0
            fixes.append(samples[i])
        if len(fixes) == 6 or (
            i and math.dist(samples[i - 1][1:3], samples[i][1:3]) > 1.4
        ):
            break
    fixes.reverse()
    if len(fixes) < 3:
        return
    # Require two spatially independent baselines over a recent window.
    # One historical outlier is allowed, never the latest visual observation.
    hit = registration(fixes)
    if not hit and len(fixes) >= 5:
        votes = []
        for i in range(len(fixes) - 1):
            candidate = registration(fixes[:i] + fixes[i + 1 :])
            if candidate:
                votes.append(candidate)
        if votes:
            hit = votes[0]
            for other, _ in votes[1:]:
                if any(
                    math.dist(other.point(*src), hit[0].point(*src)) > 0.25
                    for src, _ in hit[1]
                ):
                    return
    if hit:
        return hit, gap


def register_maps(recent, indices, cache, gaps=None):
    """Fuse independent visual fixes with base odometry at a segment boundary."""
    result = {}
    for key, x, y, a, jpeg in reversed(recent):
        query = None
        if not jpeg:
            continue
        for ref, blob in indices:
            if (ref, key) not in cache:
                if query is None:
                    query = query_features(jpeg)
                cache[ref, key] = locate(blob, query)
    for ref, _ in indices:
        fixes = [(cache.get((ref, k)), x, y, a) for k, x, y, a, _ in reversed(recent)]
        tracked = track_registration(fixes)
        if tracked:
            result[ref], gap = tracked
            if gaps is not None:
                gaps[ref] = gap
    return result


def home_support(start, now, pairs):
    """Compare relative motion in each map's own metric frame, including reverse views."""
    if not start.distance(now) <= 0.5:
        return 0
    votes = 0
    for origin, here in pairs:
        if not origin or not here or min(origin["inliers"], here["inliers"]) < 15:
            continue
        a = start.yaw - origin["yaw"]
        x, y = here["x"] - origin["x"], here["y"] - origin["y"]
        c, s = math.cos(a), math.sin(a)
        delta = math.hypot(
            start.x + c * x - s * y - now.x, start.y + s * x + c * y - now.y
        )
        if not (
            math.hypot(x, y) <= 0.60
            and delta <= 0.32
            and abs(wrap(here["yaw"] + a - now.yaw)) <= math.radians(15)
        ):
            return 0
        votes += 1
    return votes if votes >= 2 else 0


def verify_home(mark, now, indices, cache, jpeg):
    # Cache only the original anchor. Every confirmation gets a live query.
    available = {ref: blob for ref, blob in indices if cache.get((ref, mark.id))}
    if len(available) < 2:
        return 0
    query = query_features(jpeg)
    return home_support(
        mark.pose,
        now,
        ((cache[ref, mark.id], locate(blob, query)) for ref, blob in available.items()),
    )
