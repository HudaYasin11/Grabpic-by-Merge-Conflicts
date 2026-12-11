"""add event isolation and encrypted embedding column

Revision ID: 0002
Revises: 0001
"""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE images ADD COLUMN IF NOT EXISTS event_id VARCHAR(64) NOT NULL DEFAULT 'default'")
    op.execute("CREATE INDEX IF NOT EXISTS images_event_idx ON images (event_id)")
    op.execute("ALTER TABLE images DROP CONSTRAINT IF EXISTS images_sha256_key")
    op.execute("ALTER TABLE images ADD CONSTRAINT uq_images_event_sha256 UNIQUE (event_id, sha256)")

    op.execute("ALTER TABLE faces ADD COLUMN IF NOT EXISTS event_id VARCHAR(64) NOT NULL DEFAULT 'default'")
    op.execute("ALTER TABLE faces ADD COLUMN IF NOT EXISTS embedding_enc BYTEA")
    op.execute("CREATE INDEX IF NOT EXISTS faces_event_idx ON faces (event_id)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS faces_event_idx")
    op.execute("ALTER TABLE faces DROP COLUMN IF EXISTS embedding_enc")
    op.execute("ALTER TABLE faces DROP COLUMN IF EXISTS event_id")

    op.execute("ALTER TABLE images DROP CONSTRAINT IF EXISTS uq_images_event_sha256")
    op.execute("ALTER TABLE images ADD CONSTRAINT images_sha256_key UNIQUE (sha256)")
    op.execute("DROP INDEX IF EXISTS images_event_idx")
    op.execute("ALTER TABLE images DROP COLUMN IF EXISTS event_id")
