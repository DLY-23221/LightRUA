"""Offline monocular structure from motion, with independent odometry alignment."""

import argparse
import json
import sqlite3
import tempfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def fit_plane(src, dst):
    # PyCOLMAP 4.2 rejects rank-two (flat floor) destinations. OpenCV's
    # Umeyama handles these, provided there are two independent baselines.
    import pycolmap as p

    selected = np.ones(len(src), bool)
    for threshold in (0.7, 0.35, 0.35):
        if (
            selected.sum() < 5
            or np.linalg.svd(
                dst[selected] - dst[selected].mean(axis=0), compute_uv=False
            )[1]
            < 0.35
        ):
            return None
        try:
            rt, scale = cv2.estimateAffine3D(
                src[selected], dst[selected], force_rotation=True
            )
        except cv2.error:
            return None
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(rt).all():
            return None
        selected = (
            np.linalg.norm(scale * src @ rt[:, :3].T + rt[:, 3] - dst, axis=1)
            <= threshold
        )
    return p.Sim3d(scale, p.Rotation3d(rt[:, :3]), rt[:, 3])


def fit_oriented(src, dst, axes, headings):
    """Resolve roll on a straight baseline using the mounted camera's up axis."""
    import pycolmap as p

    if len(src) < 8 or not all(
        np.isfinite(a).all() for a in (src, dst, axes, headings)
    ):
        return
    radius = np.linalg.norm(src - src.mean(axis=0))
    if radius < 1e-6 or np.linalg.norm(np.ptp(dst, axis=0)) < 1.5:
        return
    scale = np.linalg.norm(dst - dst.mean(axis=0)) / radius
    up = -axes[:, 1, :] / scale
    vertical = [0.0, 0.0, 1.0]
    augmented = np.vstack((src, src + up, src - up))
    targets = np.vstack((dst, dst + vertical, dst - vertical))
    sim = p.estimate_sim3d(augmented, targets)
    if sim is None:
        # Exactly straight samples plus up are planar. Use the same rank-two
        # solver as for a planar odometry trajectory.
        sim = fit_plane(augmented, targets)
    if sim is None or not np.isfinite(sim.matrix()).all() or sim.scale <= 0:
        return
    # Independent yaw observations are used only for validation.
    rot = sim.rotation.matrix()
    front = axes[:, 2, :] @ rot.T
    upright = (-axes[:, 1, :] @ rot.T)[:, 2]
    agreement = front[:, 0] * np.cos(headings) + front[:, 1] * np.sin(headings)
    if np.mean((agreement > np.cos(np.deg2rad(18))) & (upright > 0.94)) < 0.90:
        return
    return sim


def align(rec, poses):
    images = [im for im in rec.images.values() if im.has_pose and im.name in poses]
    if len(images) < 5:
        return
    src = np.array([im.projection_center() for im in images])
    samples = np.array([poses[im.name] for im in images])
    dst = samples[:, :3]
    sim = fit_plane(src, dst)
    oriented = sim is None
    if oriented:
        if (
            samples.shape[1] < 4
            or np.linalg.svd(dst - dst.mean(axis=0), compute_uv=False)[1] >= 0.35
        ):
            return
        axes = np.array([im.cam_from_world().rotation.matrix() for im in images])
        sim = fit_oriented(src, dst, axes, samples[:, 3])
        if sim is None:
            return
    distances = np.linalg.norm(np.array([sim * x for x in src]) - dst, axis=1)
    good = distances <= 0.35
    if good.sum() < max(5, len(images) * (0.9 if oriented else 0.65)):
        return
    xy = dst[good, :2]
    if oriented:
        if np.linalg.norm(np.ptp(xy, axis=0)) < 1.5:
            return
    elif np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)[-1] < 0.35:
        return
    rec.transform(sim)
    return distances, oriented


def reconstruct(db, run, root, prior=""):
    import pycolmap as p

    images = root / "images"
    images.mkdir()
    sparse = root / "models"
    sparse.mkdir()
    mask = root / "camera.png"
    m = Image.new("L", (384, 216), 255)
    ImageDraw.Draw(m).rectangle((280, 0, 384, 216), fill=0)
    m.save(mask)
    path = root / "features.db"
    anchors = [
        json.loads(r[0])
        for r in db.execute(
            "select data from run_events where run=? and json_extract(data,'$.kind')='frame'",
            (run,),
        )
    ]
    trials = {
        v[0]
        for v in db.execute(
            "select distinct json_extract(data,'$.trial') from run_events where run=?",
            (run,),
        )
        if v[0]
    }
    for trial in sorted(trials):
        if not trial.isalnum():
            continue
        source = Path(".runtime/trials") / (trial + ".json")
        if source.exists():
            anchors.extend(
                dict(stamp=r["t"], pose=r)
                for r in json.loads(source.read_text())["samples"]
            )
    poses = {}
    rows = db.execute(
        "select stamp,jpeg from run_rgb where run=? order by stamp", (run,)
    )
    count = 0
    for count, (stamp, jpeg) in enumerate(rows, 1):
        name = f"{count:05d}.png"
        Image.open(BytesIO(jpeg)).convert("RGB").resize((384, 216)).save(images / name)
        anchor = min(anchors, key=lambda a: abs(a["stamp"] - stamp), default=None)
        if anchor and abs(anchor["stamp"] - stamp) < 0.05 and anchor.get("pose"):
            pose = anchor["pose"]
            poses[name] = (pose["x"], pose["y"], 0.0, pose.get("yaw", np.nan))
    if count < 6:
        raise ValueError("可用图像不足")
    p.extract_features(
        path,
        images,
        camera_mode=p.CameraMode.SINGLE,
        reader_options=p.ImageReaderOptions(
            camera_mask_path=mask, camera_model="SIMPLE_RADIAL", camera_params=prior
        ),
        extraction_options=p.FeatureExtractionOptions(num_threads=1),
        device=p.Device.cpu,
    )
    p.match_sequential(
        path,
        matching_options=p.FeatureMatchingOptions(num_threads=1),
        pairing_options=p.SequentialPairingOptions(overlap=10, quadratic_overlap=True),
        device=p.Device.cpu,
    )
    recs = p.incremental_mapping(
        path,
        images,
        sparse,
        options=p.IncrementalPipelineOptions(
            num_threads=1,
            min_model_size=5,
            random_seed=0,
            ba_use_gpu=False,
            mapper={
                "init_min_num_inliers": 50,
                "abs_pose_min_num_inliers": 18,
                "num_threads": 1,
            },
        ),
    )
    models = sorted(recs.values(), key=lambda r: r.num_reg_images(), reverse=True)
    parts, errors, used = [], [], set()
    oriented = 0
    for rec in models:
        names = {im.name for im in rec.images.values() if im.has_pose}
        if used & names or rec.num_points3D() < 40:
            continue
        stats = align(rec, poses)
        if not stats:
            continue
        try:
            packed = pack(rec, root)
        except ValueError:
            continue
        used.update(names)
        errors.extend(stats[0])
        oriented += int(stats[1])
        parts.append((rec, packed))
        if len(parts) >= 4:
            break
    if parts:
        return parts, dict(
            anchors=len(errors),
            inliers=int(np.sum(np.array(errors) <= 0.35)),
            median_m=round(float(np.median(errors)), 3),
            registered=len(used),
            frames=count,
            points=sum(rec.num_points3D() for rec, _ in parts),
            components=len(parts),
            oriented=oriented,
        )
    raise ValueError("单目重建未可靠对齐到里程坐标系")


def pack(rec, root):
    import pycolmap as p

    db = p.Database.open(root / "features.db")
    try:
        camera = next(iter(rec.cameras.values()))
        descriptors = {
            im.image_id: db.read_descriptors(im.image_id).data.copy()
            for im in rec.images.values()
            if im.has_pose
        }
        xyz, features = [], []
        points = sorted(rec.points3D.values(), key=lambda q: -q.track.length())
        for point in points[:6000]:
            if point.error > 2.0 or point.track.length() < 3:
                continue
            d = np.array(
                [descriptors[m.image_id][m.point2D_idx] for m in point.track.elements],
                dtype=np.float32,
            )
            features.append(d.mean(axis=0))
            xyz.append(point.xyz)
        if len(xyz) < 40:
            raise ValueError("稳定三维特征不足")
        return camera.params.copy(), np.array(xyz), np.array(features)
    finally:
        db.close()


def build(db, run, root):
    # Same front camera, same normalized image dimensions. Refine this
    # initialization independently per model. Ignore unrelated sites.
    prior = ""
    if db.execute("select 1 from sqlite_master where name='sfm_maps'").fetchone():
        row = db.execute(
            "select features from sfm_maps where site=(select site from run_rgb where run=? limit 1) and run<>? order by rowid desc limit 1",
            (run, run),
        ).fetchone()
        if row:
            with np.load(BytesIO(row[0]), allow_pickle=False) as model:
                prior = ",".join(f"{v:.8g}" for v in model["params"])
    parts, info = reconstruct(db, run, root, prior)
    info["camera_prior"] = bool(prior)
    models = [rec for rec, _ in parts]
    cameras, xyz, features = zip(*(item for _, item in parts))
    blob = BytesIO()
    np.savez_compressed(
        blob,
        params=cameras[0],
        xyz=np.vstack(xyz),
        features=np.vstack(features),
        cameras=cameras,
        counts=[len(a) for a in xyz],
    )
    index = blob.getvalue()
    info["stable"] = sum(map(len, xyz))
    from environment import ply

    points = [
        q
        for rec in models
        for q in rec.points3D.values()
        if q.error <= 2 and q.track.length() >= 3
    ]
    (root / "map.ply").write_bytes(
        ply(np.array([q.xyz for q in points]), np.array([q.color for q in points]))
    )
    # The sparse localization index remains independent of estimated surfaces.
    try:
        import environment

        if environment.MODEL.is_file():
            cloud, stats = environment.reconstruct_environment(models, root)
            (root / "environment.ply").write_bytes(cloud)
            (root / "environment.ply").replace(root / "map.ply")
            info["environment"] = stats
        else:
            info["environment_error"] = "本地未安装深度权重"
    except Exception as exc:
        info["environment_error"] = (
            str(exc)[:60] if isinstance(exc, ValueError) else type(exc).__name__
        )

    (root / "index.npz").write_bytes(index)
    (root / "stats.json").write_text(json.dumps(info, allow_nan=False))
    print(info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--db", type=Path, default=Path(".runtime/places.db"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    db = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    (run,) = [
        r[0]
        for r in db.execute(
            "select distinct run from run_rgb where substr(run,1,?)=?",
            (len(args.run), args.run),
        )
    ]
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        root = Path(tmp)
        build(db, run, root)
        for item in ["map.ply", "index.npz", "stats.json"]:
            (root / item).replace(args.output / item)


def process(db_path, run):
    import os
    import subprocess
    import sys

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                run,
                "--db",
                str(db_path),
                "--output",
                tmp,
            ],
            env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
            cwd=Path(__file__).parent,
            timeout=180,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if result.returncode:
            last = result.stderr.decode(errors="replace").splitlines()
            if last and last[-1].startswith("ValueError: "):
                raise ValueError(last[-1][12:][:80])
            raise ValueError("COLMAP 重建失败，检查图像数量和拍摄视角")
        return (
            json.loads((root / "stats.json").read_text()),
            (root / "index.npz").read_bytes(),
            (root / "map.ply").read_bytes(),
        )
