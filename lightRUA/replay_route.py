"""Offline only. No motor SDK, camera, network service or cloud client."""

import argparse
import hashlib
import io
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from trail import Guide, Mark, Pose

ROOT = Path(__file__).resolve().parent / ".runtime"
MODEL = ROOT / "lotis"
SHA = "dec56bc54a7e360a988d67b17c88ee92771a18c69bf41e72db6c063382ae7004"


@dataclass(frozen=True)
class Frame:
    id: int
    pose: Pose
    node: int | None
    jpeg: bytes


def load_route(path, prefix, through):
    if not prefix or any(c not in "0123456789abcdef" for c in prefix):
        raise ValueError("需要实机路线编号或唯一前缀")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = list(
            db.execute(
                "SELECT site,run,id,x,y,yaw,node,jpeg FROM route_frames WHERE run LIKE ? ORDER BY id",
                (prefix + "%",),
            )
        )
    if len({r[:2] for r in rows}) != 1:
        raise ValueError("找不到唯一的路线")
    frames = [Frame(k, Pose(x, y, a), n, img) for _, _, k, x, y, a, n, img in rows]
    cut = next((i for i, f in enumerate(frames) if f.id == through), None)
    if cut is None or cut == 0 or cut == len(frames) - 1:
        raise ValueError("请指定去程最后一帧，且保留独立的返程数据")
    return frames[: cut + 1], frames[cut + 1 :]


def replay(ref, samples, requests=()):
    if not samples or any(b["t"] < a["t"] for a, b in zip(samples, samples[1:])):
        raise ValueError("底盘样本为空或时间顺序错误")
    guide = Guide([Mark(m.id, m.pose, m.node) for m in reversed(ref)])
    hint = guide.hint(Pose.from_row(samples[0]))
    distances = [ref[0].pose.distance(Pose.from_row(row)) for row in samples]
    first = brake = frame = later = None
    for row in samples:
        pose = Pose.from_row(row)
        if guide.reached(pose):
            # End at the first brake. A new observation would be required to resume.
            brake = round(row["t"] - samples[0]["t"], 3)
            frame = guide.path[guide.target].id
            later = sum(cmd["t"] > row["t"] for cmd in requests)
            if guide.cursor == len(ref) - 1 and guide.terminal_near(pose):
                first = brake
            break
    return dict(
        initial_frame=hint["frame"],
        brake_s=brake,
        brake_frame=frame,
        later_requests=later,
        candidate_s=first,
        closest_m=round(min(distances), 3),
        end_m=round(distances[-1], 3),
    )


def view_group(ref, query):
    # Diagnostic labels only. Never pass odometry into the visual retriever.
    angles = [
        abs(math.remainder(query.pose.yaw - r.pose.yaw, math.tau))
        for r in ref
        if query.pose.distance(r.pose) <= 1
    ]
    if not angles:
        return "no_nearby_ref"
    angle = math.degrees(min(angles))
    return "aligned" if angle <= 45 else "reverse" if angle >= 135 else "oblique"


def evaluate(ref, queries, indices):
    if (
        not queries
        or len(indices) != len(queries)
        or any(not 0 <= i < len(ref) for i in indices)
    ):
        raise ValueError("结果数量或下标不匹配")
    distances = [q.pose.distance(ref[i].pose) for q, i in zip(queries, indices)]
    groups = {}
    matches = []
    for q, i, d in zip(queries, indices, distances):
        group = groups.setdefault(view_group(ref, q), dict(count=0, within_1m=0))
        group["count"] += 1
        group["within_1m"] += int(d <= 1)
        matches.append([q.id, ref[i].id, round(d, 2)])
    return dict(
        queries=len(queries),
        covered_queries=len(queries) - groups.get("no_nearby_ref", {}).get("count", 0),
        within_1m=sum(d <= 1.0 for d in distances),
        median_m=round(statistics.median(distances), 3),
        by_view=groups,
        worst=sorted(matches, key=lambda row: -row[2])[:3],
        matches=matches,
    )


def choose_weights(root, explicit):
    if explicit:
        return backbone_path(explicit)
    candidates = sorted(root.glob("dinov3_vitb16_pretrain*.pth"))
    if len(candidates) > 1:
        raise ValueError("发现多个原生权重，请用 DINOV3_WEIGHTS 指定其中一个")
    if candidates:
        return candidates[0]
    hf = root / "dinov3-vitb16"
    if (hf / "model.safetensors").is_file():
        return backbone_path(hf)
    raise ValueError(
        f"等待 Meta ViT-B/16 原生 .pth 文件，请放在 {root} 或设置 DINOV3_WEIGHTS"
    )


def backbone_path(weights):
    if weights:
        path = Path(weights).expanduser()
        if path.name == "model.safetensors":
            path = path.parent
        if path.is_dir():
            for name in ("config.json", "model.safetensors"):
                if not (path / name).is_file():
                    raise ValueError(f"DINOv3 目录缺少 {name}")
            return path
        if path.is_file() and path.suffix == ".pth":
            return path
    raise ValueError(
        "请将 DINOV3_WEIGHTS 设为本机 Hugging Face 模型目录或官方 .pth 文件"
    )


def patch_tokens(hidden, registers):
    # LoTIS preprocesses each frame to 224 x 224. Only the 14 x 14 patch tokens
    # belong in its spatial grid, excluding CLS and all register tokens.
    if hidden.shape[1:] != (1 + registers + 196, 768):
        raise ValueError("DINOv3 输出与 LoTIS 需要的 14×14×768 特征不符")
    return hidden[:, 1 + registers :]


def backbone(path):
    import torch

    if path.is_file():
        if path.name.endswith("-73cec8be.pth"):
            with path.open("rb") as f:
                if (
                    not hashlib.file_digest(f, "sha256")
                    .hexdigest()
                    .startswith("73cec8be")
                ):
                    raise ValueError("DINOv3 权重摘要与文件名不符")
        sys.path.insert(0, str(MODEL / "dinov3"))
        from dinov3.hub.backbones import dinov3_vitb16

        model = dinov3_vitb16(pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.eval()

    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    cfg = DINOv3ViTConfig.from_pretrained(path, local_files_only=True)
    if (
        cfg.patch_size,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
    ) != (16, 768, 12, 12):
        raise ValueError("请选择 DINOv3 ViT-B/16 LVD-1689M")

    class HFBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, info = DINOv3ViTModel.from_pretrained(
                path,
                config=cfg,
                local_files_only=True,
                use_safetensors=True,
                output_loading_info=True,
            )
            if info.get("missing_keys") or info.get("mismatched_keys"):
                raise ValueError("DINOv3 权重缺失或不匹配")

        def forward_features(self, images):
            output = self.encoder(pixel_values=images)
            return {
                "x_norm_patchtokens": patch_tokens(
                    output.last_hidden_state, cfg.num_register_tokens
                )
            }

    return HFBackbone().eval()


def localizer(weights, checkpoint):
    import torch

    sys.path.insert(0, str(MODEL / "lotis"))
    from lotis import TrajectoryLocalizer
    from lotis.config import load_config
    from lotis.model import LoTIS

    # Use the public constructor so the offline adapter doesn't modify LoTIS
    # or replace its module-level extractor factory at runtime.
    settings = vars(load_config(MODEL / "final_config.yaml")).copy()
    settings["heads"] = settings.pop("prediction_heads")
    model = LoTIS(
        input_patches=(14, 14),
        dropout=0.0,
        attention_dropout=0.0,
        droppath=0.0,
        **settings,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    result = model.load_state_dict(
        {k.replace("._orig_mod", ""): v for k, v in state.items()}, strict=False
    )
    if result.missing_keys:
        raise ValueError(f"LoTIS 权重缺失 {result.missing_keys[:3]}")
    return TrajectoryLocalizer(
        model, backbone(weights), device="cpu", max_seq_len=settings["max_seq_len"]
    )


def projections(ref, query, output):
    """LoTIS predicts image-plane visibility, not a distance-to-goal probability."""
    points = []
    p = query.pose
    for r, score, coords in zip(ref, output.visibility, output.coords, strict=True):
        row, col = map(float, coords)
        if not all(map(math.isfinite, (score, row, col))) or not 0 <= score <= 1:
            raise ValueError("LoTIS 输出异常")
        if score <= 0.5 or max(abs(row), abs(col)) > 1:
            continue
        forward = (r.pose.x - p.x) * math.cos(p.yaw) + (r.pose.y - p.y) * math.sin(
            p.yaw
        )
        points.append(
            dict(
                id=r.id,
                x=round((1 + col) / 2, 4),
                y=round((1 + row) / 2, 4),
                score=round(float(score), 4),
                behind=forward < 0,
            )
        )
    return points


def load_lotis(weights):
    weights = choose_weights(MODEL, weights)
    checkpoint = MODEL / "final_model.pth"
    if (
        not checkpoint.is_file()
        or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA
    ):
        raise ValueError("LoTIS 权重未通过完整性检查")
    import torch

    torch.set_num_threads(4)
    return localizer(weights, checkpoint)


def lotis(ref, queries, weights, detail=False):
    if len(ref) > 40:
        raise ValueError("请选取最多 40 帧的去程序列，避免索引因下采样错位")
    engine = load_lotis(weights)

    def image(f):
        return Image.open(io.BytesIO(f.jpeg)).convert("RGB")

    enc = engine.encode_trajectory([image(f) for f in ref])
    matches = []
    times = []
    visible = {}
    for q in queries:
        start = time.perf_counter()
        result = engine.localize(image(q), enc)
        times.append((time.perf_counter() - start) * 1000)
        matches.append(result.closest_frame())
        visible[str(q.id)] = projections(ref, q, result)
    report = dict(
        evaluate(ref, queries, matches), median_query_ms=round(statistics.median(times))
    )
    report["visible_frames"] = sum(bool(v) for v in visible.values())
    report["behind_frames"] = sum(any(p["behind"] for p in v) for v in visible.values())
    if detail:
        report["visible"] = visible
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--through", type=int, required=True, help="去程最后一帧")
    p.add_argument("--trial", help="独立复查一段运动记录的文件名前缀")
    p.add_argument("--leg-end", type=int, help="从哪一去程帧开始反向回放")
    p.add_argument("--model", choices=("none", "dino", "lotis"), default="none")
    p.add_argument(
        "--lotis-json", action="store_true", help="供离线回放界面读取可见路标"
    )
    args = p.parse_args()
    ref, queries = load_route(ROOT / "places.db", args.run, args.through)
    if args.lotis_json:
        report = lotis(ref, queries, os.getenv("DINOV3_WEIGHTS"), detail=True)
        print(json.dumps(report, allow_nan=False))
        return
    print("去程", len(ref), "返程", len(queries), "仅离线估计，不能确认实机到达")
    if args.trial:
        files = [
            f for f in (ROOT / "trials").glob("*.json") if f.stem.startswith(args.trial)
        ]
        if len(files) != 1:
            raise ValueError("无法唯一匹配底盘记录")
        d = json.loads(files[0].read_text())
        if any(
            cmd.get("run") and not cmd["run"].startswith(args.run)
            for cmd in d.get("nav_commands", [])
        ):
            raise ValueError("轨迹与底盘记录所属任务不同")
        if not any(cmd.get("run") for cmd in d.get("nav_commands", [])):
            print("旧记录无任务关联，按指定路段回放")
        leg = [r for r in ref if args.leg_end is None or r.id <= args.leg_end]
        if len(leg) < 2 or args.leg_end and leg[-1].id != args.leg_end:
            raise ValueError("无效的路段终点")
        print("原记录定轨回放", replay(leg, d["samples"], d.get("nav_commands", [])))
    if args.model == "dino":
        from local_vision import Retriever

        engine = Retriever()
        photos = [(i, f.jpeg) for i, f in enumerate(ref)]
        matches = [engine.rank(q.jpeg, photos)[0][0] for q in queries]
        print(engine.backend, evaluate(ref, queries, matches))
    if args.model == "lotis":
        print("LoTIS", lotis(ref, queries, os.getenv("DINOV3_WEIGHTS")))


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(str(exc))
