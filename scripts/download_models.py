"""Pre-download the InsightFace model so runtime needs no network."""
from insightface.app import FaceAnalysis

if __name__ == "__main__":
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print("buffalo_l downloaded and loadable")
