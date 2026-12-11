import io

import numpy as np
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.core.security import decrypt_embedding_bytes, encrypt_embedding_bytes, protect_embedding
from app.db.models import Face
from app.services.cluster import rebuild_identities
from app.services.ingest import ingest_folder
from app.storage.s3 import S3Storage
from tests.fake_engine import FakeEngine, person_vec, photo, vec_with_cos


def test_rebuild_enforces_same_image_constraint_and_scalable_mode(db, photos):
    (photos / "twins.jpg").write_bytes(photo({"person": "x"}, {"person": "x", "cos": 0.96}))
    (photos / "solo.jpg").write_bytes(photo({"person": "x", "cos": 0.95}))
    ingest_folder(db, FakeEngine(), storage=__import__("app.storage.local", fromlist=["LocalStorage"]).LocalStorage(str(photos)))

    # Exact constrained rebuild must keep the two faces in twins.jpg separate (>= 2 identities)
    n_exact = rebuild_identities(db, cluster_threshold=0.50, event_id="default", max_exact_faces=5000)
    assert n_exact == 2

    # Scalable fallback (max_exact_faces=2) must also keep same-image faces separate
    n_fast = rebuild_identities(db, cluster_threshold=0.50, event_id="default", max_exact_faces=2)
    assert n_fast == 2


def test_embedding_protection_and_encryption_roundtrip(db, photos):
    v1 = person_vec("alice")
    v2 = vec_with_cos(v1, 0.85)
    p1 = protect_embedding(v1, "secret-key")
    p2 = protect_embedding(v2, "secret-key")
    assert not np.allclose(p1, v1)
    assert float(p1 @ p2) == pytest.approx(float(v1 @ v2), abs=1e-4)

    blob = encrypt_embedding_bytes(v1, "secret-key", aad=b"face1")
    assert blob is not None
    recovered = decrypt_embedding_bytes(blob, "secret-key", aad=b"face1")
    assert np.allclose(recovered, v1)
    with pytest.raises(ValueError):
        decrypt_embedding_bytes(blob, "secret-key", aad=b"wrong-aad")

    # End-to-end ingest + encrypted storage + search
    from app.storage.local import LocalStorage
    from app.services.search import find_matches

    (photos / "a.jpg").write_bytes(photo({"person": "alice"}))
    s = Settings(embedding_key="secret-key")
    ingest_folder(db, FakeEngine(), LocalStorage(str(photos)), settings=s)
    face = db.execute(select(Face)).scalar_one()
    assert face.embedding_enc is not None
    assert not np.allclose(np.asarray(face.embedding, dtype=np.float32), v1)
    assert len(find_matches(db, protect_embedding(v1, "secret-key"), 0.40, 10)) == 1


def test_s3_storage_backend():
    class FakePaginator:
        def paginate(self, Bucket, Prefix):
            assert Bucket == "my-bucket"
            return [{"Contents": [
                {"Key": f"{Prefix}b.png"},
                {"Key": f"{Prefix}notes.txt"},
                {"Key": f"{Prefix}sub/a.jpg"},
            ]}]

    class FakeS3:
        def get_paginator(self, name):
            return FakePaginator()

        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(f"{Bucket}:{Key}".encode())}

        def generate_presigned_url(self, op, Params, ExpiresIn):
            return f"https://s3.example/{Params['Bucket']}/{Params['Key']}?exp={ExpiresIn}"

    s3 = S3Storage(bucket="my-bucket", prefix="photos", client=FakeS3())
    assert list(s3.list_images("ev1")) == ["b.png", "sub/a.jpg"]
    assert s3.read("sub/a.jpg", "ev1") == b"my-bucket:photos/ev1/sub/a.jpg"
    assert s3.abspath("sub/a.jpg", "ev1") is None
    assert "photos/ev1/sub/a.jpg" in s3.presigned_url("sub/a.jpg", "ev1")
    with pytest.raises(ValueError):
        s3.read("../escape.jpg", "ev1")
