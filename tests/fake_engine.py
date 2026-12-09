"""Deterministic stand-in for InsightFace. Test 'images' are JSON bytes describing faces."""
import hashlib
import json

import numpy as np

from app.services.face_engine import AnalysisResult, DetectedFace, InvalidImageError


def person_vec(name: str) -> np.ndarray:
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


def vec_with_cos(base: np.ndarray, cos: float) -> np.ndarray:
    r = np.random.default_rng(12345).normal(size=512)
    r -= (r @ base) * base
    r /= np.linalg.norm(r)
    return (cos * base + np.sqrt(1 - cos**2) * r).astype(np.float32)


def photo(*faces: dict, w: int = 640, h: int = 480) -> bytes:
    return json.dumps({"w": w, "h": h, "faces": list(faces)}).encode()


class FakeEngine:
    loaded = True

    def analyze(self, data: bytes) -> AnalysisResult:
        try:
            spec = json.loads(data.decode())
            faces_spec = spec["faces"]
        except Exception as exc:
            raise InvalidImageError("File is not a decodable image") from exc
        faces = []
        for f in faces_spec:
            emb = person_vec(f["person"])
            if "cos" in f:
                emb = vec_with_cos(emb, f["cos"])
            px = f.get("px", 120)
            faces.append(DetectedFace((0, 0, px, px), f.get("score", 0.99), emb, px))
        return AnalysisResult(spec.get("w", 640), spec.get("h", 480), faces)
