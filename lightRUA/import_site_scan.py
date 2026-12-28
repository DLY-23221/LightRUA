"""Install a surveyed site once. Input is a calibrated COLMAP scan, never a run."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import cv2
import numpy as np

PLY = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])


def orthographic(ply, out):
    with ply.open("rb") as f:
        header = f.read(8192).split(b"end_header\n", 1)[0] + b"end_header\n"
        count = int(header.split(b"element vertex ")[1].splitlines()[0])
    if (
        b"format binary_little_endian 1.0" not in header
        or header.splitlines()[3:-1]
        != [
            b"property float x",
            b"property float y",
            b"property float z",
            b"property uchar red",
            b"property uchar green",
            b"property uchar blue",
        ]
        or ply.stat().st_size != len(header) + count * PLY.itemsize
    ):
        raise ValueError("Expected packed binary XYZ RGB")
    cloud = np.memmap(ply, mode="r", dtype=PLY, offset=len(header))
    x, y, z = cloud["xyz"].T
    if not np.isfinite(cloud["xyz"]).all():
        raise ValueError("Non-finite scan coordinates")
    # Pixel edges, metric XY (north is +Y). Draw the topmost observed sample.
    scale = 96
    left, bottom = np.floor(cloud["xyz"][:, :2].min(0)) - 0.2
    right, top = np.ceil(cloud["xyz"][:, :2].max(0)) + 0.2
    w, h = int(np.ceil((right - left) * scale)), int(np.ceil((top - bottom) * scale))
    col = ((x - left) * scale).astype("i")
    row = ((top - y) * scale).astype("i")
    ids = np.full((h, w), -1, np.int32)
    order = np.argsort(z, kind="stable")
    ids[row[order], col[order]] = order
    known = ids >= 0
    # Only join samples within a single 2.4 cm voxel. Leave larger gaps open.
    distance, label = cv2.distanceTransformWithLabels(
        (~known).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    near = ids[known][label - 1]
    height = cv2.medianBlur(z[near], 5)
    color = cv2.medianBlur(cloud["rgb"][near], 3).astype(np.float32)
    shade = np.ones((h, w), np.float32)
    for r in (4, 14, 32):
        local = cv2.GaussianBlur(height, (0, 0), r)
        shade -= np.clip((local - height) * 0.4, 0, 0.14)
    # Preserve the camera colours, with subtle relief shading around vertical edges.
    rgb = np.clip((color * 1.08 + 6) * shade[:, :, None], 0, 255).astype("uint8")
    alpha = np.clip((2.8 - distance) * 255, 0, 255).astype("uint8")
    rgb[alpha == 0] = 0
    assert cv2.imwrite(
        str(out), np.dstack([rgb[:, :, ::-1], alpha]), [cv2.IMWRITE_PNG_COMPRESSION, 5]
    )
    return {
        "count": count,
        "bounds": [
            float(left),
            float(top - h / scale),
            float(left + w / scale),
            float(top),
        ],
    }


def index(scan, out):
    root = scan / "tri2"
    names = (root / "names").read_text().splitlines()
    obs = np.loadtxt(root / "obs")
    xyz = np.loadtxt(root / "xyz")
    poses = np.loadtxt(root / "result")
    k = np.loadtxt(root / "intrinsic")
    sums = np.zeros((len(xyz), 128), np.float32)
    seen = np.zeros(len(xyz), np.int32)
    with sqlite3.connect(
        (scan / "feat.db").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        for i, name in enumerate(names):
            n, kcols, key, desc = db.execute(
                """select k.rows,k.cols,k.data,d.data from images
            join keypoints k using(image_id) join descriptors d using(image_id) where name=?""",
                (name,),
            ).fetchone()
            coords = np.frombuffer(key, "<f4").reshape(n, kcols)[:, :2]
            descriptors = np.frombuffer(desc, "u1").reshape(n, 128)
            rows = obs[obs[:, 1] == i]
            points = rows[:, 0].astype(int)
            r = cv2.Rodrigues(poses[i, 3:])[0]
            cam = (xyz[points] - poses[i, :3]) @ r.T
            xy = cam[:, :2] / cam[:, 2, None]
            d2 = (xy**2).sum(1)
            pix = k[1:3] + xy * (k[0] * (1 + d2 * (k[3] + d2 * k[4])))[:, None]
            valid = (
                (np.linalg.norm(pix - rows[:, 2:], axis=1) < 2.5)
                & (cam[:, 2] > 0.35)
                & (d2 < 3.9)
            )
            keys = {
                (round(float(u), 2), round(float(v), 2)): j
                for j, (u, v) in enumerate(coords)
            }
            match = [
                (p, keys[(round(float(u), 2), round(float(v), 2))])
                for p, (u, v) in zip(points[valid], rows[valid, 2:])
                if (round(float(u), 2), round(float(v), 2)) in keys
            ]
            if not match:
                continue
            pts, indices = np.array(match).T
            sums[pts] += descriptors[indices]
            seen[pts] += 1
    ok = seen >= 3
    assert ok.sum() > 1000
    desc = sums[ok]
    desc *= 512 / np.linalg.norm(desc, axis=1, keepdims=True).clip(min=1)
    np.savez(
        out,
        xyz=xyz[ok].astype("f"),
        desc=desc.round().clip(0, 255).astype("u1"),
        camera=k,
    )
    return len(names), int(ok.sum())


def install(source, dest):
    if dest.exists():
        raise FileExistsError(f"底图已存在，不能覆盖 {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "base"
        staging.mkdir()
        ply = staging / "room.ply"
        shutil.copyfile(source / "deliverables/indoor.ply", ply)
        info = orthographic(ply, staging / "plan.png")
        info["views"], info["features"] = index(
            source / "next", staging / "localize.npz"
        )
        info["revision"] = hashlib.sha256(ply.read_bytes()).hexdigest()[:20]
        info["site"] = "默认场地"
        (staging / "manifest.json").write_text(json.dumps(info, ensure_ascii=False))
        for f in staging.iterdir():
            f.chmod(0o400)
        staging.rename(dest)
        print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument(
        "--dest", type=Path, default=Path(__file__).parent / ".runtime/site-scan"
    )
    a = p.parse_args()
    install(a.source, a.dest)
