"""InsightFace wrapper. Everything else depends only on `get_engine()` so tests can swap it."""
import io
import logging
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import get_settings

log = logging.getLogger("grabpic.engine")


class InvalidImageError(ValueError):
    """Bytes could not be decoded as an image."""


@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]
    det_score: float
    embedding: np.ndarray  # L2-normalised float32[512]
    face_px: float         # min(width, height) of the bbox


@dataclass
class AnalysisResult:
    width: int
    height: int
    faces: list[DetectedFace]


def _downscale_for_inference(img: Image.Image, max_dim: int) -> tuple[Image.Image, float]:
    """Resize oversized photos before numpy conversion to cap RAM on small containers."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_dim:
        return img, 1.0
    scale = max_dim / float(longest)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(new_size, Image.Resampling.BILINEAR), scale


class FaceEngine:
    def __init__(self) -> None:
        import sys
        import types

        try:
            from insightface.thirdparty.face3d.mesh.cython import mesh_core_cython  # noqa: F401
        except ImportError:
            # mesh_core_cython is only used by 3D mask rendering, not FaceAnalysis
            sys.modules.setdefault(
                "insightface.thirdparty.face3d.mesh.cython.mesh_core_cython",
                types.ModuleType("insightface.thirdparty.face3d.mesh.cython.mesh_core_cython"),
            )
        from insightface.app import FaceAnalysis

        s = get_settings()
        self._det_size = s.det_size
        self._app = FaceAnalysis(
            name=s.model_name,
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=-1, det_size=(s.det_size, s.det_size))
        self.loaded = True
        log.info("InsightFace model %s loaded", s.model_name)

    def analyze(self, data: bytes) -> AnalysisResult:
        try:
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError("File is not a decodable image") from exc
        width, height = img.size
        max_dim = max(self._det_size, 1280)
        work_img, scale = _downscale_for_inference(img, max_dim)
        if work_img is not img:
            img.close()
        bgr = np.asarray(work_img)[:, :, ::-1].copy()
        work_img.close()

        inv = 1.0 / scale
        faces = []
        for f in self._app.get(bgr):
            x1, y1, x2, y2 = (float(v) * inv for v in f.bbox)
            faces.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    det_score=float(f.det_score),
                    embedding=np.asarray(f.normed_embedding, dtype=np.float32),
                    face_px=min(x2 - x1, y2 - y1),
                )
            )
        del bgr
        return AnalysisResult(width, height, faces)


@lru_cache
def get_engine() -> FaceEngine:
    return FaceEngine()
