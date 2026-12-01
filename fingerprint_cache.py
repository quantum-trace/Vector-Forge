import sqlite3
import hashlib
import json

from pathlib import Path
from PIL import Image, ImageOps
from duplicate_detection import perceptual_hash

PROJECT = Path(__file__).resolve().parent

CACHE_PATH = PROJECT / "data/image_fingerprints.sqlite3"
MAPPING_PATH = PROJECT / "image_ids.json"


def connect_cache():
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(CACHE_PATH, timeout=30)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS fingerprints (
            image_id INTEGER PRIMARY KEY,
            image_key TEXT UNIQUE NOT NULL,
            sha256 TEXT NOT NULL,
            pixel_hash TEXT NOT NULL,
            phash TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            file_size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_sha256
        ON fingerprints(sha256)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_pixel_hash
        ON fingerprints(pixel_hash)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_phash
        ON fingerprints(phash)
    """)

    conn.commit()

    return conn


def resolve_image_path(key):
    if key.startswith(("coco/", "visual_genome/", "open_images/")):
        dataset, filename = key.split("/", 1)

        return PROJECT / "datasets" / dataset / "images" / filename

    return PROJECT / "images" / key


def calculate_fingerprint(path):
    stat = path.stat()

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

        width, height = image.size

        pixel_hasher = hashlib.sha256()
        pixel_hasher.update(f"{width}x{height}:RGB:".encode())
        pixel_hasher.update(image.tobytes())

        pixel_hash = pixel_hasher.hexdigest()

        phash = str(perceptual_hash(image))

    return (
        sha256,
        pixel_hash,
        phash,
        width,
        height,
        stat.st_size,
        stat.st_mtime_ns,
    )


if __name__ == "__main__":

    conn = connect_cache()

    print("Fingerprint database:", CACHE_PATH)

    tables = conn.execute("""
        SELECT name FROM sqlite_master
        WHERE type = 'table'
    """).fetchall()

    print("Tables:", tables)

    columns = conn.execute(
        "PRAGMA table_info(fingerprints)"
    ).fetchall()

    print("\nDATABASE SCHEMA:")

    for column in columns:
        print(column[1], ":", column[2])

    conn.close()

    print("\nFingerprint cache initialized successfully")


def upsert_fingerprint(conn, image_id, key, path=None):
    """Register or update a single image fingerprint."""

    path = Path(path) if path is not None else resolve_image_path(key)

    fingerprint = calculate_fingerprint(path)

    conn.execute("""
        INSERT INTO fingerprints (
            image_id,
            image_key,
            sha256,
            pixel_hash,
            phash,
            width,
            height,
            file_size,
            mtime_ns
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT(image_id) DO UPDATE SET
            image_key = excluded.image_key,
            sha256 = excluded.sha256,
            pixel_hash = excluded.pixel_hash,
            phash = excluded.phash,
            width = excluded.width,
            height = excluded.height,
            file_size = excluded.file_size,
            mtime_ns = excluded.mtime_ns
    """, (int(image_id), key, *fingerprint))


def synchronize_fingerprints(mapping=None):
    """Synchronize the fingerprint cache with the image mapping.

    Run while other collection writers are stopped.
    """

    if mapping is None:
        mapping = json.loads(MAPPING_PATH.read_text())

    expected = {
        int(image_id): key
        for key, image_id in mapping.items()
    }

    if len(expected) != len(mapping):
        raise ValueError("Duplicate image IDs in mapping")

    conn = connect_cache()

    report = {
        "mapped": len(mapping),
        "added": 0,
        "updated": 0,
        "unchanged": 0,
        "stale_removed": 0,
        "failed": 0,
        "errors": [],
    }

    try:
        conn.execute("BEGIN IMMEDIATE")

        cached = {
            row[0]: row[1:]
            for row in conn.execute("""
                SELECT image_id, image_key,
                       file_size, mtime_ns
                FROM fingerprints
            """)
        }

        for image_id, entry in cached.items():

            if expected.get(image_id) != entry[0]:

                conn.execute("""
                    DELETE FROM fingerprints
                    WHERE image_id = ?
                """, (image_id,))

                report["stale_removed"] += 1

        for image_id, key in expected.items():

            try:
                path = resolve_image_path(key)
                stat = path.stat()

                existing = cached.get(image_id)

                if existing == (
                    key, stat.st_size, stat.st_mtime_ns
                ):
                    report["unchanged"] += 1
                    continue

                upsert_fingerprint(
                    conn, image_id, key, path
                )

                if existing is None or existing[0] != key:
                    report["added"] += 1
                else:
                    report["updated"] += 1

            except Exception as error:

                conn.execute("""
                    DELETE FROM fingerprints
                    WHERE image_id = ?
                """, (image_id,))

                report["failed"] += 1

                report["errors"].append({
                    "image_id": image_id,
                    "key": key,
                    "error": str(error),
                })

        report["cached"] = conn.execute("""
            SELECT COUNT(*) FROM fingerprints
        """).fetchone()[0]

        report["integrity"] = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if report["integrity"] != "ok":
            raise RuntimeError("Fingerprint integrity check failed")

        conn.commit()

        return report

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()
