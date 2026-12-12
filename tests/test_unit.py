import io
import zipfile

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core.config import Settings, normalize_database_url
from app.core.security import (
    SlidingWindowRateLimiter,
    build_image_url,
    decrypt_embedding_bytes,
    encrypt_embedding_bytes,
    protect_embedding,
    sign_image_token,
    validate_event_id,
    verify_image_token,
)
from app.main import app
from app.services.cluster import _exact_constrained_cluster, _scalable_constrained_cluster
from app.services.drive_ingest import (
    DriveImportError,
    fetch_drive_bundle,
    fetch_drive_items,
    iter_drive_plan,
    parse_drive_url,
    plan_drive_fetch,
)
from app.services.face_engine import _downscale_for_inference
from app.services.ingest import sanitize_rel_path, unpack_uploaded_items
from app.storage.local import LocalStorage
from tests.fake_engine import person_vec, vec_with_cos


def test_normalize_database_url():
    assert normalize_database_url("postgresql://u:p@h:5432/d") == "postgresql+psycopg://u:p@h:5432/d"
    assert normalize_database_url("postgres://u:p@h:5432/d") == "postgresql+psycopg://u:p@h:5432/d"
    assert normalize_database_url("postgresql+psycopg://u:p@h:5432/d") == "postgresql+psycopg://u:p@h:5432/d"


def test_event_id_validation_and_local_storage_isolation(tmp_path):
    assert validate_event_id("event-2026_a") == "event-2026_a"
    with pytest.raises(HTTPException):
        validate_event_id("../escape")
    with pytest.raises(HTTPException):
        validate_event_id("bad/slash")

    (tmp_path / "root.jpg").write_bytes(b"root")
    (tmp_path / "gala").mkdir()
    (tmp_path / "gala" / "a.jpg").write_bytes(b"gala")

    st = LocalStorage(str(tmp_path))
    assert list(st.list_images("gala")) == ["a.jpg"]
    assert st.read("a.jpg", "gala") == b"gala"
    with pytest.raises(ValueError):
        st.read("../root.jpg", "gala")


def test_signed_url_tokens_and_expiry():
    s = Settings(signing_secret="top-secret", url_ttl_sec=60)
    url = build_image_url("img-1", "ev-1", s)
    assert url.startswith("/images/img-1/file?token=")
    tok = url.split("token=", 1)[1]
    assert verify_image_token(tok, "img-1", "ev-1", "top-secret")
    assert not verify_image_token(tok, "img-2", "ev-1", "top-secret")
    assert not verify_image_token(tok, "img-1", "ev-2", "top-secret")
    assert not verify_image_token(tok, "img-1", "ev-1", "wrong-secret")

    expired = sign_image_token("img-1", "ev-1", "top-secret", ttl_sec=0)
    # Force an already-past timestamp
    past = f"1.{expired.split('.', 1)[1]}"
    assert not verify_image_token(past, "img-1", "ev-1", "top-secret")


def test_rate_limiter_sliding_window():
    rl = SlidingWindowRateLimiter(window_sec=60.0)
    assert rl.check("search:1.2.3.4", 2)[0] is True
    assert rl.check("search:1.2.3.4", 2)[0] is True
    ok, retry = rl.check("search:1.2.3.4", 2)
    assert ok is False and retry >= 1
    assert rl.check("search:5.6.7.8", 2)[0] is True


def test_embedding_projection_and_encryption_unit():
    v1 = person_vec("alice")
    v2 = vec_with_cos(v1, 0.88)
    p1 = protect_embedding(v1, "key-1")
    p2 = protect_embedding(v2, "key-1")
    assert not np.allclose(p1, v1)
    assert float(p1 @ p2) == pytest.approx(float(v1 @ v2), abs=1e-4)

    blob = encrypt_embedding_bytes(v1, "key-1", aad=b"id-1")
    assert blob is not None
    assert np.allclose(decrypt_embedding_bytes(blob, "key-1", aad=b"id-1"), v1)
    with pytest.raises(ValueError):
        decrypt_embedding_bytes(blob, "key-2", aad=b"id-1")


def test_constrained_clustering_algorithms_unit():
    a = person_vec("alice")
    a_near = vec_with_cos(a, 0.96)
    a_other = vec_with_cos(a, 0.94)
    x = np.vstack([a, a_near, a_other])
    # Faces 0 and 1 share image 100 -> must NOT merge even though cosine is 0.96
    face_imgs = [{100}, {100}, {200}]

    exact = _exact_constrained_cluster(x, face_imgs, cluster_threshold=0.50)
    assert len(exact) == 2
    assert all(not ({0, 1}.issubset(set(g))) for g in exact)

    scalable = _scalable_constrained_cluster(x, face_imgs, cluster_threshold=0.50)
    assert len(scalable) == 2
    assert all(not ({0, 1}.issubset(set(g))) for g in scalable)


def test_app_openapi_and_ui_routes_without_db():
    # FastAPI routes, OpenAPI schema, and static HTML load cleanly without DB
    with TestClient(app, raise_server_exceptions=False) as c:
        r_ui = c.get("/")
        assert r_ui.status_code == 200 and "Download all (ZIP)" in r_ui.text
        assert "Choose Folder" in r_ui.text and "Import from Drive" in r_ui.text
        r_api = c.get("/openapi.json")
        assert r_api.status_code == 200
        paths = r_api.json()["paths"]
        assert "/images/export" in paths and "/events" in paths
        assert "/ingest/upload" in paths and "/ingest/drive" in paths
        assert "/ingest/drive/start" in paths and "/ingest/jobs/{job_id}" in paths


def test_unpack_uploaded_items_and_zip_slip_guard():
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("day1/alice.jpg", b"jpgbytes")
        zf.writestr("__MACOSX/._alice.jpg", b"junk")
        zf.writestr("notes.txt", b"ignore")
    items = unpack_uploaded_items([("bundle.zip", zbuf.getvalue()), ("folder/bob.png", b"pngbytes")], 1024 * 1024, 10)
    assert items == [("day1/alice.jpg", b"jpgbytes"), ("folder/bob.png", b"pngbytes")]

    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.jpg", b"bad")
    with pytest.raises(ValueError):
        unpack_uploaded_items([("bad.zip", bad_zip.getvalue())], 1024 * 1024, 10)
    with pytest.raises(ValueError):
        sanitize_rel_path("../secret.jpg")


def test_drive_url_parser_and_ssrf_guard():
    assert parse_drive_url("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQr") == (
        "folder", "1AbCdEfGhIjKlMnOpQr"
    )
    assert parse_drive_url("https://drive.google.com/file/d/1XyZ_0123456789abc/view?usp=sharing") == (
        "file", "1XyZ_0123456789abc"
    )
    assert parse_drive_url("https://drive.google.com/open?id=1XyZ_0123456789abc") == (
        "file", "1XyZ_0123456789abc"
    )
    with pytest.raises(DriveImportError):
        parse_drive_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(DriveImportError):
        parse_drive_url("https://evil.example.com/drive/folders/1AbCdEfGhIjKlMnOpQr")


def test_drive_fetcher_public_folder_and_file():
    root_html = """
    <html><body>
      <a href="https://drive.google.com/drive/folders/1SubFolder123456">
        <div class="flip-entry-title">Day1</div>
      </a>
      <a href="https://drive.google.com/file/d/1FileIdZebra1234/view">
        <div class="flip-entry-title">zebra.jpg</div>
      </a>
      <a href="https://drive.google.com/file/d/1FileIdVideo1234/view">
        <div class="flip-entry-title">highlight.mp4</div>
      </a>
      <a href="https://drive.google.com/file/d/1FileIdTwo12345/view">
        <div class="flip-entry-title">readme.txt</div>
      </a>
    </body></html>
    """
    sub_html = """
    <html><body>
      <a href="https://drive.google.com/file/d/1FileIdAlpha1234/view">
        <div class="flip-entry-title">alpha.png</div>
      </a>
      <a href="https://drive.google.com/file/d/1FileIdClip12345/view">
        <div class="flip-entry-title">clip.MOV</div>
      </a>
    </body></html>
    """

    requested_ids: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "embeddedfolderview?id=1FolderId12345" in u:
            return httpx.Response(200, text=root_html, headers={"content-type": "text/html"})
        if "embeddedfolderview?id=1SubFolder123456" in u:
            return httpx.Response(200, text=sub_html, headers={"content-type": "text/html"})
        if "1FileIdZebra1234" in u:
            requested_ids.append("zebra")
            return httpx.Response(200, content=b"zebra-jpeg", headers={"content-type": "image/jpeg"})
        if "1FileIdAlpha1234" in u:
            requested_ids.append("alpha")
            return httpx.Response(200, content=b"alpha-png", headers={"content-type": "image/png"})
        if "1FileIdSingleVid1" in u:
            return httpx.Response(200, content=b"video-bytes", headers={"content-type": "video/mp4"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        bundle = fetch_drive_bundle("https://drive.google.com/drive/folders/1FolderId12345", client=client)
        # Sorted alphabetically across root + subfolder; highlight.mp4, clip.MOV, readme.txt never downloaded
        assert bundle.items == [("Day1/alpha.png", b"alpha-png"), ("zebra.jpg", b"zebra-jpeg")]
        assert bundle.skipped_non_images == 3
        assert requested_ids == ["alpha", "zebra"]

        single = fetch_drive_items("https://drive.google.com/file/d/1FileIdZebra1234/view", client=client)
        assert single == [("1FileIdZebra1234.jpg", b"zebra-jpeg")]

        with pytest.raises(DriveImportError):
            fetch_drive_bundle("https://drive.google.com/file/d/1FileIdSingleVid1/view", client=client)

    # Redirect to accounts.google.com signals private link
    def private_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="login",
            request=httpx.Request("GET", "https://accounts.google.com/ServiceLogin"),
        )

    with httpx.Client(transport=httpx.MockTransport(private_handler)) as client:
        with pytest.raises(DriveImportError):
            fetch_drive_items("https://drive.google.com/drive/folders/1FolderId12345", client=client)


def test_default_20mb_upload_limit():
    s = Settings()
    assert s.max_upload_mb == 20
    big_16mb = b"\xff\xd8\xff" + b"0" * (16 * 1024 * 1024)
    items = unpack_uploaded_items([("large_photo.jpg", big_16mb)], s.max_upload_mb * 1024 * 1024, s.max_ingest_files)
    assert len(items) == 1 and len(items[0][1]) == len(big_16mb)


def test_downscale_for_inference_and_streaming_plan():
    from PIL import Image as PILImage
    import io
    import uuid
    from app.api.images import _get_or_make_thumb

    big = PILImage.new("RGB", (4000, 3000))
    scaled, scale = _downscale_for_inference(big, 1280)
    assert scaled.size == (1280, 960)
    assert round(1280 / scale) == 4000 and round(960 / scale) == 3000

    buf = io.BytesIO()
    PILImage.new("RGB", (1200, 900), color="red").save(buf, format="JPEG")
    tp = _get_or_make_thumb(uuid.uuid4(), None, buf.getvalue())
    assert tp.is_file()
    with PILImage.open(tp) as th:
        assert max(th.size) <= 480

    html = '<a href="https://drive.google.com/file/d/1FileA123456789/view"><div class="flip-entry-title">a.jpg</div></a>'
    def handler(request: httpx.Request) -> httpx.Response:
        if "embeddedfolderview" in str(request.url):
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(200, content=b"img-bytes", headers={"content-type": "image/jpeg"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        plan = plan_drive_fetch("https://drive.google.com/drive/folders/1FolderId12345", client=client)
        assert plan.entries == [("1FileA123456789", "a.jpg")]
        gen = iter_drive_plan(plan, client=client)
        assert list(gen) == [("a.jpg", b"img-bytes")]
