import os

import pytest
import psycopg
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.core.security import rate_limiter
from app.db.models import Base
from app.db.session import get_db
from app.main import app
from app.services.face_engine import get_engine
from app.storage.local import LocalStorage, get_storage
from tests.fake_engine import FakeEngine

TEST_URL = os.getenv("TEST_DATABASE_URL", "postgresql+psycopg://grabpic:grabpic@localhost:5432/grabpic_test")


def _ensure_database() -> None:
    url = make_url(TEST_URL)
    admin = url.set(database="postgres", drivername="postgresql").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as c:
        if not c.execute("SELECT 1 FROM pg_database WHERE datname=%s", (url.database,)).fetchone():
            c.execute(f'CREATE DATABASE "{url.database}"')


@pytest.fixture(scope="session")
def db_engine():
    _ensure_database()
    eng = create_engine(TEST_URL)
    with eng.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(eng)
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def db(db_engine):
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE image_faces, faces, images CASCADE"))
    session = sessionmaker(bind=db_engine, autoflush=False, expire_on_commit=False)()
    yield session
    session.close()


@pytest.fixture
def photos(tmp_path):
    return tmp_path


@pytest.fixture
def client(db_engine, db, photos):
    factory = sessionmaker(bind=db_engine, autoflush=False, expire_on_commit=False)

    def _db():
        s = factory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_engine] = lambda: FakeEngine()
    app.dependency_overrides[get_storage] = lambda: LocalStorage(str(photos))
    rate_limiter.reset()
    get_settings.cache_clear()
    yield TestClient(app)
    app.dependency_overrides.clear()
    rate_limiter.reset()
    get_settings.cache_clear()
