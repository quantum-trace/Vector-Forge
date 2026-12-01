"""Persistent image-text relevance score cache."""

import math
import sqlite3
import hashlib
from pathlib import Path

from PIL import ImageOps

PROJECT = Path(__file__).resolve().parent

CACHE_PATH = PROJECT / "data" / "relevance_scores.sqlite3"

# Change this identifier whenever model weights,
# preprocessing or scoring behavior changes.
MODEL_VERSION = "blip-itm-base-coco-v1-max35"


def connect_cache():

    CACHE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(
        CACHE_PATH,
        timeout=30,
    )

    conn.execute("PRAGMA journal_mode=WAL")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS relevance_scores (
            image_hash TEXT NOT NULL,
            query TEXT NOT NULL,
            model_version TEXT NOT NULL,
            score REAL NOT NULL
                CHECK(score >= 0 AND score <= 1),
            created_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,

            PRIMARY KEY (
                image_hash,
                query,
                model_version
            )
        )
    """)

    conn.commit()

    return conn


def normalize_query(query):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    return query.strip()


def image_fingerprint(image):

    image = ImageOps.exif_transpose(image).convert("RGB")

    width, height = image.size

    digest = hashlib.sha256()

    digest.update(
        f"{width}x{height}:RGB:".encode()
    )

    digest.update(image.tobytes())

    return digest.hexdigest()


def get_score(conn, image_hash, query):

    row = conn.execute("""
        SELECT score
        FROM relevance_scores
        WHERE image_hash = ?
          AND query = ?
          AND model_version = ?
    """, (
        image_hash,
        normalize_query(query),
        MODEL_VERSION,
    )).fetchone()

    return None if row is None else float(row[0])


def save_score(conn, image_hash, query, score):

    score = float(score)

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid relevance score")

    conn.execute("""
        INSERT INTO relevance_scores (
            image_hash,
            query,
            model_version,
            score
        )
        VALUES (?, ?, ?, ?)

        ON CONFLICT (
            image_hash,
            query,
            model_version
        )

        DO UPDATE SET
            score = excluded.score,
            created_at = CURRENT_TIMESTAMP
    """, (
        image_hash,
        normalize_query(query),
        MODEL_VERSION,
        score,
    ))

    conn.commit()


def cache_stats(conn):

    count = conn.execute("""
        SELECT COUNT(*)
        FROM relevance_scores
    """).fetchone()[0]

    return {
        "cached_scores": count,
        "integrity": conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0],
    }
