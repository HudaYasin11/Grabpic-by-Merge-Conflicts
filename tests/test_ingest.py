from sqlalchemy import func, select

from app.db.models import Face, Image, ImageFace
from tests.fake_engine import photo


def write(photos, name, data):
    (photos / name).write_bytes(data)


def counts(db):
    c = lambda m: db.execute(select(func.count()).select_from(m)).scalar_one()
    return c(Image), c(Face), c(ImageFace)


def seed(photos):
    write(photos, "a.jpg", photo({"person": "alice"}, {"person": "bob"}))
    write(photos, "b.jpg", photo({"person": "alice"}))
    write(photos, "c.jpg", photo({"person": "bob"}, {"person": "carol"}))


def test_idempotent_ingest(client, db, photos):
    seed(photos)
    r1 = client.post("/ingest").json()
    assert r1["new"] == 3 and r1["skipped"] == 0 and r1["faces_detected"] == 5
    before = counts(db)
    r2 = client.post("/ingest").json()
    assert r2["new"] == 0 and r2["skipped"] == 3
    assert counts(db) == before == (3, 5, 5)


def test_corrupt_file_does_not_abort_batch(client, db, photos):
    write(photos, "bad.jpg", b"garbage")
    write(photos, "ok.jpg", photo({"person": "alice"}))
    r = client.post("/ingest").json()
    assert r["failed"] == 1 and r["new"] == 1
    assert db.execute(select(Image).where(Image.status == "failed")).scalar_one().path == "bad.jpg"
    r2 = client.post("/ingest").json()  # ok.jpg skipped; bad.jpg is retried (and fails again) without duplicating rows
    assert r2["skipped"] == 1 and r2["failed"] == 1
    assert db.execute(select(func.count()).select_from(Image)).scalar_one() == 2


def test_three_faces_make_three_rows(client, db, photos):
    write(photos, "g.png", photo({"person": "a"}, {"person": "b"}, {"person": "c"}))
    client.post("/ingest")
    assert counts(db) == (1, 3, 3)


def test_no_faces_status(client, db, photos):
    write(photos, "land.jpg", photo())
    assert client.post("/ingest").json()["no_faces"] == 1
    assert db.execute(select(Image)).scalar_one().status == "no_faces"


def test_low_score_faces_are_not_stored(client, db, photos):
    write(photos, "x.jpg", photo({"person": "a", "score": 0.2}))
    client.post("/ingest")
    assert counts(db) == (1, 0, 0)


def test_small_faces_below_min_face_px_are_not_stored(client, db, photos):
    write(photos, "tiny.jpg", photo({"person": "a", "px": 20}))
    client.post("/ingest")
    assert counts(db) == (1, 0, 0)
    assert db.execute(select(Image)).scalar_one().status == "no_faces"


def test_many_to_many(client, db, photos):
    seed(photos)
    client.post("/ingest")
    idents = {}
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        img = db.execute(select(Image).where(Image.path == name)).scalar_one()
        rows = db.execute(select(Face.identity_id).join(ImageFace, ImageFace.face_id == Face.id)
                          .where(ImageFace.image_id == img.id)).scalars().all()
        idents[name] = set(rows)
    assert len(idents["a.jpg"]) == 2 and len(idents["c.jpg"]) == 2    # one image -> many identities
    alice = idents["a.jpg"] & idents["b.jpg"]
    bob = idents["a.jpg"] & idents["c.jpg"]
    assert len(alice) == 1 and len(bob) == 1 and alice != bob           # one identity -> many images
    assert len(set().union(*idents.values())) == 3                      # alice, bob, carol


def test_same_image_faces_never_share_identity(client, db, photos):
    write(photos, "twins.jpg", photo({"person": "x"}, {"person": "x", "cos": 0.95}))
    client.post("/ingest")
    ids = db.execute(select(Face.identity_id)).scalars().all()
    assert len(ids) == 2 and ids[0] != ids[1]


def test_cluster_rebuild(client, db, photos):
    seed(photos)
    client.post("/ingest")
    assert client.post("/cluster/rebuild").json()["identities"] == 3
