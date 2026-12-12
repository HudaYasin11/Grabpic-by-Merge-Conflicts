import uuid

from app.db.models import Face, Image, ImageFace
from tests.fake_engine import photo
from tests.conftest import *  # noqa


def ingest(client, photos):
    (photos / "a.jpg").write_bytes(photo({"person": "alice"}, {"person": "bob"}))
    (photos / "b.jpg").write_bytes(photo({"person": "alice", "cos": 0.9}))
    (photos / "c.jpg").write_bytes(photo({"person": "bob"}))
    client.post("/ingest")


def search(client, data):
    return client.post("/search/selfie", files={"selfie": ("s.jpg", data, "image/jpeg")})


def test_identical_vector_matches(client, photos):
    ingest(client, photos)
    r = search(client, photo({"person": "alice"})).json()
    assert r["status"] == "matched"
    assert len(r["matches"]) == 1 and r["matches"][0]["image_count"] == 2
    assert r["matches"][0]["confidence"] > 0.99


def test_near_vector_matches(client, photos):
    ingest(client, photos)
    r = search(client, photo({"person": "alice", "cos": 0.8})).json()
    assert r["status"] == "matched"


def test_unknown_person_is_no_match(client, photos):
    ingest(client, photos)
    r = search(client, photo({"person": "stranger"})).json()
    assert r["status"] == "no_match" and r["matches"] == []


def test_threshold_boundary(client, photos):
    (photos / "only.jpg").write_bytes(photo({"person": "alice"}))
    client.post("/ingest")
    assert search(client, photo({"person": "alice", "cos": 0.43})).json()["status"] == "matched"
    assert search(client, photo({"person": "alice", "cos": 0.37})).json()["status"] == "no_match"


def test_image_appears_once_when_two_faces_same_identity(client, db, photos):
    ingest(client, photos)
    # force a second face of alice's identity into a.jpg
    alice_face = db.query(Face).join(ImageFace).join(Image).filter(Image.path == "b.jpg").one()
    img = db.query(Image).filter(Image.path == "b.jpg").one()
    twin = Face(id=uuid.uuid4(), embedding=alice_face.embedding, bbox=alice_face.bbox,
                det_score=0.9, identity_id=alice_face.identity_id)
    db.add(twin); db.flush()
    db.add(ImageFace(image_id=img.id, face_id=twin.id)); db.commit()
    r = search(client, photo({"person": "alice"})).json()
    images = r["matches"][0]["images"]
    assert len(images) == len(set(images)) == 2


def test_no_face_in_selfie(client, photos):
    ingest(client, photos)
    assert search(client, photo()).json()["status"] == "no_face_detected"


def test_low_quality_selfie(client, photos):
    ingest(client, photos)
    assert search(client, photo({"person": "alice", "px": 20})).json()["status"] == "low_quality"
    assert search(client, photo({"person": "alice", "score": 0.3})).json()["status"] == "low_quality"


def test_multiple_faces_uses_largest(client, photos):
    ingest(client, photos)
    r = search(client, photo({"person": "stranger", "px": 50}, {"person": "alice", "px": 200})).json()
    assert r["multiple_faces_in_selfie"] is True and r["status"] == "matched"


def test_non_image_upload_422(client):
    assert search(client, b"not an image").status_code == 422


def test_oversize_413(client):
    assert search(client, b"x" * (20 * 1024 * 1024 + 1)).status_code == 413


def test_empty_upload_422(client):
    assert search(client, b"").status_code == 422
