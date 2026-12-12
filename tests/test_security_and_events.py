import io
import zipfile

from app.core.config import Settings, get_settings, normalize_database_url
from app.core.security import rate_limiter
from tests.fake_engine import photo


def _with_settings(client, **overrides):
    s = Settings(**overrides)
    client.app.dependency_overrides[get_settings] = lambda: s
    return s


def test_database_url_driver_normalization():
    assert normalize_database_url("postgresql://u:p@host:5432/db").startswith("postgresql+psycopg://")
    assert normalize_database_url("postgres://u:p@host:5432/db").startswith("postgresql+psycopg://")
    assert normalize_database_url("postgresql+psycopg://u:p@host:5432/db").startswith("postgresql+psycopg://")


def test_admin_api_key_protects_mutating_routes(client, photos):
    (photos / "a.jpg").write_bytes(photo({"person": "alice"}))
    _with_settings(client, admin_api_key="secret-admin")

    assert client.post("/ingest").status_code == 401
    assert client.post("/ingest", headers={"X-API-Key": "wrong"}).status_code == 403
    assert client.post("/cluster/rebuild").status_code == 401

    r = client.post("/ingest", headers={"X-API-Key": "secret-admin"})
    assert r.status_code == 200 and r.json()["new"] == 1

    res = client.post("/search/selfie", files={"selfie": ("s.jpg", photo({"person": "alice"}), "image/jpeg")}).json()
    fid = res["matches"][0]["face_id"]

    assert client.delete(f"/faces/{fid}").status_code == 401
    assert client.delete(f"/faces/{fid}", headers={"Authorization": "Bearer secret-admin"}).status_code == 200


def test_signed_image_urls_and_zip_export(client, photos):
    (photos / "a.jpg").write_bytes(photo({"person": "alice"}))
    _with_settings(client, admin_api_key="admin-k", signing_secret="sign-k")

    assert client.post("/ingest", headers={"X-API-Key": "admin-k"}).status_code == 200
    res = client.post("/search/selfie", files={"selfie": ("s.jpg", photo({"person": "alice"}), "image/jpeg")}).json()
    img_id = res["matches"][0]["images"][0]
    signed_url = res["matches"][0]["image_urls"][0]
    assert "?token=" in signed_url

    # Unsigned file access is blocked
    assert client.get(f"/images/{img_id}/file").status_code == 403
    assert client.get(f"/images/{img_id}/file?token=bad.sig").status_code == 403
    # Signed URL or admin key works
    assert client.get(signed_url).status_code == 200
    assert client.get(f"/images/{img_id}/file", headers={"X-API-Key": "admin-k"}).status_code == 200

    # ZIP export requires valid token when signing_secret is configured
    assert client.post("/images/export", json={"event_id": "default", "image_ids": [img_id]}).status_code == 403
    tok = signed_url.split("token=", 1)[1]
    zres = client.post(
        "/images/export",
        json={"event_id": "default", "image_ids": [img_id], "tokens": {img_id: tok}},
    )
    assert zres.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zres.content)) as zf:
        assert zf.namelist() == ["a.jpg"]


def test_event_isolation(client, photos):
    (photos / "ev1").mkdir()
    (photos / "ev2").mkdir()
    shared = photo({"person": "alice"})
    (photos / "ev1" / "one.jpg").write_bytes(shared)
    (photos / "ev2" / "two.jpg").write_bytes(photo({"person": "bob"}))

    assert client.post("/ingest?event_id=ev1").json()["new"] == 1
    assert client.post("/ingest?event_id=ev2").json()["new"] == 1
    assert set(client.get("/events").json()["events"]) == {"ev1", "ev2"}

    # Alice exists in ev1, not in ev2
    r1 = client.post("/search/selfie?event_id=ev1", files={"selfie": ("s.jpg", shared, "image/jpeg")}).json()
    r2 = client.post("/search/selfie?event_id=ev2", files={"selfie": ("s.jpg", shared, "image/jpeg")}).json()
    assert r1["status"] == "matched" and len(r1["matches"][0]["images"]) == 1
    assert r2["status"] == "no_match"

    # Cross-event image lookup returns 404
    ev1_img = r1["matches"][0]["images"][0]
    assert client.get(f"/images/{ev1_img}?event_id=ev2").status_code == 404
    assert client.get("/stats?event_id=ev1").json()["images"] == 1
    assert client.get("/stats?event_id=ev2").json()["images"] == 1


def test_rate_limiting_returns_429(client, photos):
    rate_limiter.reset()
    _with_settings(client, search_rate_limit_per_min=2)
    payload = {"selfie": ("s.jpg", photo({"person": "alice"}), "image/jpeg")}
    assert client.post("/search/selfie", files=payload).status_code == 200
    assert client.post("/search/selfie", files=payload).status_code == 200
    r3 = client.post("/search/selfie", files=payload)
    assert r3.status_code == 429 and "Retry-After" in r3.headers


def test_upload_ingest_and_drive_ingest_endpoints(client, photos, monkeypatch):
    # Upload folder/files directly into event 'gala'
    r = client.post(
        "/ingest/upload",
        data={"event_id": "gala"},
        files=[
            ("files", ("day1/a.jpg", photo({"person": "alice"}), "image/jpeg")),
            ("files", ("day1/b.jpg", photo({"person": "alice"}), "image/jpeg")),
        ],
    )
    assert r.status_code == 200
    body = r.json()
    assert body["event_id"] == "gala" and body["new"] == 2 and body["identities"] == 1
    assert (photos / "gala" / "day1" / "a.jpg").exists()

    # Drive ingest mocked fetcher
    import app.api.ingest as ingest_api
    from app.services.drive_ingest import DriveFetchResult

    monkeypatch.setattr(
        ingest_api,
        "fetch_drive_bundle",
        lambda url, api_key, max_b, max_f: DriveFetchResult(
            items=[("drive_bob.jpg", photo({"person": "bob"}))],
            skipped_non_images=2,
        ),
    )
    dr = client.post(
        "/ingest/drive",
        json={"url": "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOp", "event_id": "gala"},
    )
    assert dr.status_code == 200 and dr.json()["new"] == 1 and dr.json()["identities"] == 2
    assert dr.json()["skipped_non_images"] == 2
    assert (photos / "gala" / "drive_bob.jpg").exists()

    # Streaming async Drive job endpoint + polling
    import time
    from app.services.drive_ingest import DriveFetchPlan

    monkeypatch.setattr(
        ingest_api,
        "plan_drive_fetch",
        lambda url, api_key="", max_files=200: DriveFetchPlan(
            kind="folder",
            target_id="1AbCdEfGhIjKlMnOp",
            entries=[("1FileCarol12345", "drive_carol.jpg")],
            skipped_non_images=1,
        ),
    )
    monkeypatch.setattr(
        ingest_api,
        "iter_drive_plan",
        lambda plan, api_key="", max_file_bytes=20 * 1024 * 1024: iter(
            [("drive_carol.jpg", photo({"person": "carol"}))]
        ),
    )
    start_res = client.post(
        "/ingest/drive/start",
        json={"url": "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOp", "event_id": "gala"},
    )
    assert start_res.status_code == 202
    job_id = start_res.json()["job_id"]
    final = None
    for _ in range(30):
        poll = client.get(f"/ingest/jobs/{job_id}")
        assert poll.status_code == 200
        final = poll.json()
        if final["status"] != "running":
            break
        time.sleep(0.05)
    assert final is not None and final["status"] == "completed"
    assert final["new"] == 1 and final["skipped_non_images"] == 1 and final["identities"] == 3
