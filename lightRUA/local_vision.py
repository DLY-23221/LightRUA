"""Local, CPU-only reference ranking. A retrieval result is never an arrival verdict."""

import hashlib
import io
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

MODEL = Path(__file__).parent / ".runtime/models/dinov2-small-int8.onnx"
SHA256 = "dfce54a839b491f395c516350ebb4a78f947e9170a6beac0f2bc5638e0f09d61"


def patch_support(previous, old_x, current, x):
    """Compare a landmark and its immediate surroundings, not the whole room."""
    # AS2-W front camera. Use a narrow band through the landmark at the
    # horizon, allowing motion and imperfect horizontal grounding in the new view.
    col = min(15, old_x * 16 // 1000)
    now = min(15, x * 16 // 1000)
    a = previous[4:9, max(0, col - 1) : col + 2].reshape(-1, previous.shape[-1])
    b = current[:, max(0, now - 3) : now + 4].reshape(-1, current.shape[-1])
    return float(np.median((a @ b.T).max(axis=1)))


class Retriever:
    def __init__(self, path=MODEL):
        self.path = path
        self.session = None
        self.cache = OrderedDict()
        self.lock = Lock()
        self.backend = "DINOv2 · CPU" if path and path.is_file() else "本地图像特征"

    def reset(self):
        with self.lock:
            self.cache.clear()

    def descriptors(self, img):
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        return self.session.run(
            None, {"pixel_values": x.transpose(2, 0, 1)[None].astype(np.float32)}
        )[0][0]

    def landmark_support(self, previous, jpeg, x):
        def grid(data):
            with Image.open(io.BytesIO(data)) as im:
                # Keep the full width. Center-cropping would shift target_x.
                img = im.convert("RGB").resize((224, 224))
            patches = self.descriptors(img)[1:].reshape(16, 16, -1)
            return patches / np.maximum(
                np.linalg.norm(patches, axis=-1, keepdims=True), 1e-8
            )

        with self.lock:
            if not previous or self.session is None or x is None:
                return None
            photo, old_x = previous
            return patch_support(grid(photo), old_x, grid(jpeg), x)

    def embed(self, jpeg):
        with Image.open(io.BytesIO(jpeg)) as im:
            im.draft("RGB", (256, 256))
            img = ImageOps.fit(
                im.convert("RGB"), (256, 256), method=Image.Resampling.BICUBIC
            ).crop((16, 16, 240, 240))
        if self.path and self.path.is_file():
            try:
                if self.session is None:
                    import onnxruntime as ort

                    if hashlib.sha256(self.path.read_bytes()).hexdigest() != SHA256:
                        raise ValueError("DINOv2 校验失败")
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    self.session = ort.InferenceSession(
                        str(self.path), opts, providers=["CPUExecutionProvider"]
                    )
                v = self.descriptors(img)[0]
                return v / max(float(np.linalg.norm(v)), 1e-8)
            except Exception:
                self.path = None
                self.session = None
                self.cache.clear()
                self.backend = "本地图像特征 · DINOv2 不可用"
                raise
        v = np.asarray(img.resize((12, 12)), dtype=np.float32).flatten() - 128
        return v / max(float(np.linalg.norm(v)), 1e-8)

    def rank(self, jpeg, photos, query=None):
        if not photos:
            return []
        with self.lock:
            if query is None:
                query = self.embed(jpeg)
            scores = []
            for node, pic in photos:
                key = hashlib.sha256(pic).digest()
                if key not in self.cache:
                    self.cache[key] = self.embed(pic)
                    # A full gallery scan should not evict the next scan's first view.
                    if len(self.cache) > max(256, len(photos)):
                        self.cache.popitem(last=False)
                self.cache.move_to_end(key)
                scores.append((node, round(float(query @ self.cache[key]), 4)))
            return sorted(scores, key=lambda p: -p[1])

    def match(self, jpeg, photos, query=None):
        by_view = self.rank(
            jpeg, [(i, image) for i, (_, image) in enumerate(photos)], query
        )
        ranked = []
        refs = {}
        for i, score in by_view:
            node, photo = photos[i]
            if node not in refs:
                refs[node] = photo
                ranked.append((node, score))
        return ranked, refs
