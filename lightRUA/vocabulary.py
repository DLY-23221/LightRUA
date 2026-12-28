"""Local open-vocabulary observations. No motion, arrival or identity by category alone."""

import re
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent / ".runtime/research/v3"
NAMES = {
    "红色灭火器": "red fire extinguisher",
    "红色椅子": "red chair",
    "白色椅子": "white chair",
    "黑色椅子": "black chair",
    "椅子": "chair",
    "办公椅": "office chair",
    "绿植": "potted plant",
    "盆栽": "potted plant",
    "灭火器": "fire extinguisher",
    "立柱": "pillar",
    "门": "door",
    "白色大门": "white door",
    "沙发": "sofa",
    "长凳": "bench",
    "桌子": "table",
    "垃圾桶": "trash can",
    "背包": "backpack",
    "人形机器人": "humanoid robot",
    "箱子": "box",
}
DEFAULT = tuple(dict.fromkeys(NAMES.values()))


def category(text):
    from planner import target_key

    key = target_key(text)
    if re.fullmatch(r"[a-zA-Z][a-zA-Z -]{1,45}", key):
        return key.casefold()
    return NAMES.get(key)


def usable(candidates, x):
    valid = []
    for d in candidates:
        left, t, r, b = d["box"]
        if (
            d["score"] < 0.25
            or left < 8
            or r > 730
            or b >= 985
            or t < 5
            or min(r - left, b - t) < 16
        ):
            continue
        if x is None or abs((left + r) * 0.5 - x) < 65:
            valid.append(d)
    return valid


def associate(candidates, x):
    valid = usable(candidates, x)
    return valid[0] if len(valid) == 1 else None


class Detections(dict):
    """Only unique hits are public to dispatch. Keep competing boxes local to this exposure."""

    def __init__(self, rows, primary):
        super().__init__()
        boxes = subject_boxes(rows, primary) if primary else []
        self.candidates = usable(boxes, None)
        self.reason = (
            "no_query"
            if not primary
            else "no_box"
            if not boxes
            else "low_score"
            if all(d["score"] < 0.25 for d in boxes)
            else "clipped"
            if not self.candidates
            else "ambiguous"
            if len(self.candidates) > 1
            else "matched"
        )


def bind_detected(obs, matches):
    hit = matches.get(-1)
    if (
        not hit
        and getattr(matches, "reason", None) == "ambiguous"
        and obs.get("target_visible")
        and obs.get("target_consistent")
        and isinstance(obs.get("target_x"), (int, float))
    ):
        pick = associate(matches.candidates, obs["target_x"])
        if pick:
            hit = dict(pick, x=(pick["box"][0] + pick["box"][2]) // 2)
    return bind_box(obs, hit)


def session(name):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(ROOT / name), opt, providers=["CPUExecutionProvider"]
    )


class World:
    def __init__(self):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.text = session("text_model_quantized.onnx")
        self.yolo = session("yolov8s-worldv2.onnx")

    @lru_cache(128)
    def embed(self, prompt):
        ids = np.asarray([self.tokenizer.encode(prompt).ids], dtype=np.int64)
        vector = self.text.run(None, {"input_ids": ids})[0][0]
        return vector / max(1e-8, np.linalg.norm(vector))

    def detect(self, jpeg, labels=DEFAULT, size=640):
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        k = size / max(h, w)
        a, b = round(w * k), round(h * k)
        x, y = (size - a) // 2, (size - b) // 2
        rgb = np.full((size, size, 3), 114, np.uint8)
        rgb[y : y + b, x : x + a] = cv2.resize(image, (a, b))[:, :, ::-1]
        batch = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        feats = np.stack([self.embed(label) for label in labels])[None]
        out = self.yolo.run(None, dict(images=batch, txt_feats=feats))[0][0].T
        scores = out[:, 4:]
        if np.min(scores) < 0 or np.max(scores) > 1:
            scores = 1 / (1 + np.exp(-np.clip(scores, -50, 50)))
        result = []
        for i, name in enumerate(labels):
            ids = np.flatnonzero(scores[:, i] > 0.12)
            boxes = out[ids, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            for j in np.asarray(
                cv2.dnn.NMSBoxes(boxes.tolist(), scores[ids, i].tolist(), 0.12, 0.5)
            ).reshape(-1):
                u, v, bw, bh = boxes[j]
                box = np.array(
                    [(u - x) / a, (v - y) / b, (u + bw - x) / a, (v + bh - y) / b]
                )
                result.append(
                    dict(
                        label=name,
                        box=np.rint(np.clip(box, 0, 1) * 1000).astype(int).tolist(),
                        score=round(float(scores[ids[j], i]), 3),
                    )
                )
        return result


@lru_cache(1)
def detector():
    return World()


def query_label(text):
    """Detector noun only. Do not discard qualifiers for identity or arrival."""
    from planner import target_key

    direct = category(text)
    if direct:
        return direct
    key = target_key(text)
    if "第" in key or re.search(r"和|或者|以及|、", key):
        return
    if re.search(r"不要|除了|不是|而非|然后|再去|接着|或是", key):
        return
    # Resolve the head noun for detection only. A room is not a bounding box.
    if re.search(r"(?:会议室|房间|办公室|教室|大厅|卧室).*?(门口|入口|门外)$", key):
        return "doorway"
    key = re.sub(r"(?:[，,]|并)?(?:走到|到达|前往)(?:其|它)$", "", key)
    names = {
        **NAMES,
        "人": "person",
        "行人": "person",
        "小车": "cart",
        "无人物流车": "delivery robot",
        "物流车": "delivery vehicle",
        "无人配送车": "delivery robot",
        "配送机器人": "delivery robot",
        "移动机器人": "mobile robot",
        "手推车": "cart",
        "推车": "cart",
        "门口": "doorway",
        "入口": "doorway",
    }
    for noun in sorted(names, key=len, reverse=True):
        if key.endswith(noun) and (noun != "人" or not key.endswith("机器人")):
            return names[noun]


def project_tile(d, bounds):
    x, y, right, bottom = bounds
    left, t, r, b = d["box"]
    if min(left, t, 1000 - r, 1000 - b) < 8:
        return
    box = [
        round(x + left * (right - x) / 1000),
        round(y + t * (bottom - y) / 1000),
        round(x + r * (right - x) / 1000),
        round(y + b * (bottom - y) / 1000),
    ]
    return dict(d, box=box, tiled=True)


def subject_boxes(rows, label):
    # A qualified subtype can support an unqualified search, never vice versa.
    result = []
    for d in sorted(rows, key=lambda r: -r["score"]):
        if d["label"] != label and not (
            label and re.sub(r"^(?:red|white|black) ", "", d["label"]) == label
        ):
            continue
        if any(
            max(abs(a - b) for a, b in zip(d["box"], old["box"])) <= 6 for old in result
        ):
            continue
        result.append(
            dict(d, label=label, detected_label=d.get("detected_label", d["label"]))
        )
    return result


def detect_subjects(model, jpeg, context):
    goals = [context["current"], *context.get("upcoming", ())]
    labels = list(dict.fromkeys(filter(None, (query_label(g["goal"]) for g in goals))))
    if not labels:
        return {}
    prompts = tuple(dict.fromkeys([*labels, *DEFAULT]))
    rows = model.detect(jpeg, prompts)
    primary = query_label(goals[0]["goal"])
    # Overlapping narrow fields for small objects on the usable side of the camera.
    # Prefer one projected tile. With a locked target but no bearing, search all three.
    if primary and not any(d["score"] >= 0.25 for d in subject_boxes(rows, primary)):
        x = context.get("detail_x")
        if x is None:
            angle = (context.get("map_hint") or {}).get("bearing_deg")
            if angle is None:
                angle = (context.get("route") or {}).get("turn_deg")
            if angle is not None:
                x = 500 - 10 * angle
        if x is None:
            weak = [d for d in rows if d["label"] == primary and d["score"] >= 0.12]
            if len(weak) == 1:
                x = (weak[0]["box"][0] + weak[0]["box"][2]) / 2
        tiles = (0, 230, 460)
        if x is not None and 10 < x < 730:
            tiles = (min(tiles, key=lambda u: abs(x - u - 160)),)
        elif x is not None or not context.get("locked_identity"):
            tiles = ()
        if tiles:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            y0, y1 = round(0.33 * h), round(0.72 * h)
            for left in tiles if w >= 640 else ():
                x0, x1 = round(left * w / 1000), round((left + 320) * w / 1000)
                tile = cv2.imencode(".jpg", image[y0:y1, x0:x1])[1].tobytes()
                bounds = (1000 * x0 / w, 1000 * y0 / h, 1000 * x1 / w, 1000 * y1 / h)
                for d in subject_boxes(model.detect(tile, prompts), primary):
                    if hit := project_tile(d, bounds):
                        rows.append(hit)
    matches = Detections(rows, primary)
    for g in goals:
        label = query_label(g["goal"])
        if not label:
            continue
        hit = associate(subject_boxes(rows, label), None)
        if hit:
            matches[g.get("step", -1)] = dict(
                hit, x=(hit["box"][0] + hit["box"][2]) // 2
            )
    return matches


def observe(jpeg, context):
    if any(
        query_label(g["goal"])
        for g in [context["current"], *context.get("upcoming", ())]
    ):
        return detect_subjects(detector(), jpeg, context)
    return {}


def bind_box(obs, hit):
    # Never overwrite a competing identity or an inconclusive observation.
    if (
        hit
        and obs.get("target_consistent")
        and obs.get("target_visible")
        and isinstance(obs.get("target_x"), (float, int))
        and isinstance(obs.get("base_y"), (float, int))
        and abs(obs["target_x"] - hit["x"]) <= 45
        and abs(obs.get("base_y", 0) - hit["box"][3]) <= 65
    ):
        return dict(
            obs,
            target_box=hit["box"],
            target_x=hit["x"],
            base_y=hit["box"][3],
            local_box=True,
        )
    return obs
