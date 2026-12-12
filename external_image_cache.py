import hashlib
import json
import sqlite3
import time

from pathlib import Path

CACHE_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "external_image_cache.sqlite3"
)

TTL_SECONDS = 86400
MAX_CACHE_BYTES = 1024 * 1024 * 1024
MAX_ENTRY_BYTES = 25 * 1024 * 1024

CACHE_VERSION = "external-image-v1"


def make_key(url, fallback_url="", referer=""):

    payload = json.dumps(
        [CACHE_VERSION, url, fallback_url, referer],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def connect_cache():

    CACHE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(
        CACHE_PATH,
        timeout=10,
    )

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS external_images (
            cache_key TEXT PRIMARY KEY,
            image_bytes BLOB NOT NULL,
            checksum TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            created_at REAL NOT NULL
        )
    """)

    conn.commit()

    return conn


def load_image(key):

    conn = connect_cache()

    try:

        row = conn.execute("""
            SELECT image_bytes, checksum, created_at
            FROM external_images
            WHERE cache_key = ?
        """, (key,)).fetchone()

        if row is None:
            return None

        image_bytes, checksum, created_at = row

        expired = (
            time.time() - created_at >= TTL_SECONDS
        )

        corrupted = (
            hashlib.sha256(image_bytes).hexdigest()
            != checksum
        )

        if expired or corrupted:

            with conn:

                conn.execute("""
                    DELETE FROM external_images
                    WHERE cache_key = ?
                    AND created_at = ?
                """, (key, created_at))

            return None

        return image_bytes

    finally:
        conn.close()


def save_image(key, image_bytes):

    if not isinstance(image_bytes, bytes):
        return False

    size = len(image_bytes)

    if size == 0 or size > MAX_ENTRY_BYTES:
        return False

    checksum = hashlib.sha256(
        image_bytes
    ).hexdigest()

    conn = connect_cache()

    try:

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            now = time.time()

            conn.execute("""
                DELETE FROM external_images
                WHERE created_at <= ?
            """, (now - TTL_SECONDS,))

            conn.execute("""
                INSERT OR REPLACE INTO external_images
                VALUES (?, ?, ?, ?, ?)
            """, (
                key,
                image_bytes,
                checksum,
                size,
                now,
            ))

            total = conn.execute("""
                SELECT COALESCE(SUM(size_bytes), 0)
                FROM external_images
            """).fetchone()[0]

            while total > MAX_CACHE_BYTES:

                oldest = conn.execute("""
                    SELECT cache_key, size_bytes
                    FROM external_images
                    ORDER BY created_at ASC
                    LIMIT 1
                """).fetchone()

                if oldest is None:
                    break

                conn.execute("""
                    DELETE FROM external_images
                    WHERE cache_key = ?
                """, (oldest[0],))

                total -= oldest[1]

        return True

    finally:
        conn.close()


def cache_stats():

    conn = connect_cache()

    try:

        count, size = conn.execute("""
            SELECT COUNT(*),
                   COALESCE(SUM(size_bytes), 0)
            FROM external_images
            WHERE created_at > ?
        """, (
            time.time() - TTL_SECONDS,
        )).fetchone()

        return {
            "cached_images": count,
            "storage_mb": round(
                size / (1024 * 1024), 3
            ),
            "ttl_seconds": TTL_SECONDS,
        }

    finally:
        conn.close()
