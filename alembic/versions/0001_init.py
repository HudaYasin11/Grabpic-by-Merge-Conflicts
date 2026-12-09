"""init schema

Revision ID: 0001
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE images (
            id UUID PRIMARY KEY,
            path TEXT NOT NULL,
            sha256 VARCHAR(64) UNIQUE NOT NULL,
            width INT, height INT,
            status TEXT NOT NULL DEFAULT 'processed',
            error TEXT,
            ingested_at TIMESTAMPTZ DEFAULT now()
        )""")
    op.execute("""
        CREATE TABLE faces (
            id UUID PRIMARY KEY,
            embedding vector(512) NOT NULL,
            bbox JSONB NOT NULL,
            det_score REAL NOT NULL,
            identity_id UUID,
            created_at TIMESTAMPTZ DEFAULT now()
        )""")
    op.execute("CREATE INDEX faces_embedding_hnsw ON faces USING hnsw (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX faces_identity_idx ON faces (identity_id)")
    op.execute("""
        CREATE TABLE image_faces (
            image_id UUID REFERENCES images(id) ON DELETE CASCADE,
            face_id UUID REFERENCES faces(id) ON DELETE CASCADE,
            PRIMARY KEY (image_id, face_id)
        )""")
    op.execute("CREATE INDEX image_faces_face_idx ON image_faces (face_id)")


def downgrade() -> None:
    op.execute("DROP TABLE image_faces; DROP TABLE faces; DROP TABLE images")
