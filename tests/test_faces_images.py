import uuid

from sqlalchemy import func, select

from app.db.models import ImageFace
from tests.fake_engine import photo


def setup(client, photos):
    (photos / "a.jpg").write_bytes(photo({"person": "alice"}, {"person": "bob"}))
    (photos / "b.jpg").write_bytes(photo({"person": "alice"}))
    client.post("/ingest")
    r = client.post("/search/selfie", files={"selfie": ("s.jpg", photo({"person": "alice"}), "image/jpeg")}).json()
    return r["matches"][0]["face_id"]


def test_face_images_identity_and_face_scope(client, photos):
    fid = setup(client, photos)
    r = client.get(f"/faces/{fid}/images").json()
    assert r["image_count"] == 2
    assert client.get(f"/faces/{fid}/images?scope=face").json()["image_count"] == 1
    assert client.get(f"/identities/{r['identity_id']}/images").json()["image_count"] == 2


def test_unknown_ids_404(client):
    u = uuid.uuid4()
    assert client.get(f"/faces/{u}/images").status_code == 404
    assert client.get(f"/images/{u}").status_code == 404
    assert client.get(f"/images/{u}/file").status_code == 404
    assert client.delete(f"/faces/{u}").status_code == 404


def test_image_detail_and_file(client, photos):
    fid = setup(client, photos)
    img = client.get(f"/faces/{fid}/images").json()["images"][0]
    d = client.get(f"/images/{img['image_id']}").json()
    assert d["status"] == "processed" and len(d["faces"]) >= 1
    assert client.get(img["url"]).status_code == 200


def test_delete_face_removes_mapping(client, db, photos):
    fid = setup(client, photos)
    assert client.delete(f"/faces/{fid}").status_code == 200
    assert db.execute(select_count(fid)).scalar_one() == 0
    assert client.get(f"/faces/{fid}/images").status_code == 404


def select_count(fid):
    return select(func.count()).select_from(ImageFace).where(ImageFace.face_id == uuid.UUID(fid))


def test_stats_and_health(client, photos):
    setup(client, photos)
    s = client.get("/stats").json()
    assert s["images"] == 2 and s["faces"] == 3 and s["identities"] == 2
    h = client.get("/health").json()
    assert h == {"status": "ok", "model_loaded": True, "db": "ok"}


def test_ui_and_docs(client):
    assert client.get("/").status_code == 200
    assert client.get("/openapi.json").status_code == 200
