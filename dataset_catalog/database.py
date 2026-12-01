"""SQLite metadata catalogue for VectorForge datasets."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


SCHEMA_VERSION = 1


class DatasetCatalog:
    """Manage dataset metadata independently of the VectorForge vector index."""

    def __init__(self, database_path):
        self.database_path = Path(database_path)
        self.schema_path = Path(__file__).with_name("schema.sql")

    @contextmanager
    def connect(self):
        """Open a configured SQLite connection and always close it."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")

        try:
            yield connection
        finally:
            connection.close()

    def initialize(self):
        """Create the catalogue schema, or validate an existing version."""
        if not self.schema_path.is_file():
            raise FileNotFoundError(
                f"Catalogue schema not found: {self.schema_path}"
            )

        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")

            current_version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            if current_version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {current_version} is newer "
                    f"than supported version {SCHEMA_VERSION}."
                )

            if current_version == SCHEMA_VERSION:
                return

            existing_tables = connection.execute("""
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            """).fetchall()

            if existing_tables:
                raise RuntimeError(
                    "Unversioned database contains existing tables. "
                    "Refusing to modify it automatically."
                )

            schema_sql = self.schema_path.read_text(encoding="utf-8")
            try:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + schema_sql
                    + f"\nPRAGMA user_version = {SCHEMA_VERSION};\n"
                    + "COMMIT;"
                )
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    @contextmanager
    def transaction(self):
        """Provide a connection with automatic commit or rollback."""
        with self.connect() as connection:
            try:
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def register_dataset(
        self,
        dataset_key,
        name,
        version=None,
        source_url=None,
        license_policy=None,
        metadata=None,
    ):
        """Register a dataset and return its catalogue ID."""
        if not dataset_key or not name:
            raise ValueError("dataset_key and name are required")

        metadata_json = json.dumps(
            metadata or {}, ensure_ascii=False, sort_keys=True
        )

        with self.transaction() as connection:
            cursor = connection.execute("""
                INSERT INTO datasets (
                    dataset_key, name, version, source_url,
                    license_policy, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_key) DO UPDATE SET
                    name = excluded.name,
                    version = excluded.version,
                    source_url = excluded.source_url,
                    license_policy = excluded.license_policy,
                    metadata_json = excluded.metadata_json
            """, (
                dataset_key, name, version, source_url,
                license_policy, metadata_json,
            ))

            row = connection.execute(
                "SELECT id FROM datasets WHERE dataset_key = ?",
                (dataset_key,),
            ).fetchone()
            return row["id"]

    def add_image(
        self,
        dataset_id,
        source_image_id,
        *,
        vector_id=None,
        filename=None,
        image_available=False,
        width=None,
        height=None,
        source_url=None,
        license_id=None,
        license_name=None,
        license_url=None,
        attribution=None,
        sha256=None,
        metadata=None,
    ):
        """Insert one image record and return its catalogue ID."""
        if not source_image_id:
            raise ValueError("source_image_id is required")

        metadata_json = json.dumps(
            metadata or {}, ensure_ascii=False, sort_keys=True
        )

        with self.transaction() as connection:
            cursor = connection.execute("""
                INSERT INTO images (
                    dataset_id, source_image_id, vector_id, filename,
                    image_available, width, height, source_url,
                    license_id, license_name, license_url,
                    attribution, sha256, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                dataset_id, source_image_id, vector_id, filename,
                int(bool(image_available)), width, height, source_url,
                license_id, license_name, license_url,
                attribution, sha256, metadata_json,
            ))
            return cursor.lastrowid

    def add_captions(self, image_id, captions, source=None, language="en"):
        """Insert multiple captions for an image; return inserted count."""
        rows = []
        for caption in captions:
            if isinstance(caption, str):
                text = caption
                caption_source = source
            else:
                text = caption["caption"]
                caption_source = caption.get("source", source)

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Captions must be non-empty strings")

            rows.append((image_id, text.strip(), caption_source, language))

        if not rows:
            return 0

        with self.transaction() as connection:
            connection.executemany("""
                INSERT INTO captions (image_id, caption, source, language)
                VALUES (?, ?, ?, ?)
            """, rows)

        return len(rows)

    def add_annotations(self, image_id, annotations):
        """Insert annotations; each item must contain annotation_type."""
        allowed_fields = {
            "annotation_type", "label", "subject", "predicate", "object",
            "bbox_x", "bbox_y", "bbox_width", "bbox_height", "metadata",
        }
        rows = []

        for annotation in annotations:
            unknown = set(annotation) - allowed_fields
            if unknown:
                raise ValueError(
                    f"Unknown annotation fields: {sorted(unknown)}"
                )

            if "annotation_type" not in annotation:
                raise ValueError("annotation_type is required")

            rows.append((
                image_id,
                annotation["annotation_type"],
                annotation.get("label"),
                annotation.get("subject"),
                annotation.get("predicate"),
                annotation.get("object"),
                annotation.get("bbox_x"),
                annotation.get("bbox_y"),
                annotation.get("bbox_width"),
                annotation.get("bbox_height"),
                json.dumps(
                    annotation.get("metadata") or {},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            ))

        if not rows:
            return 0

        with self.transaction() as connection:
            connection.executemany("""
                INSERT INTO annotations (
                    image_id, annotation_type, label, subject,
                    predicate, object, bbox_x, bbox_y,
                    bbox_width, bbox_height, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)

        return len(rows)

    def get_image(self, image_id):
        """Return an image record, or None if it does not exist."""
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM images WHERE id = ?", (image_id,)
            ).fetchone()

    def get_counts(self):
        """Return record counts for all catalogue tables."""
        with self.connect() as connection:
            return {
                table: connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]
                for table in ("datasets", "images", "captions", "annotations")
            }
