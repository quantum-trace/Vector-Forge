"""Persistent history of successfully downloaded external assets."""

import sqlite3

from pathlib import Path
from external_sources.search import _canonical_image_url

HISTORY_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "external_download_history.sqlite3"
)


def asset_keys(item):

    provider = str(
        item.get("provider") or ""
    ).strip().casefold()

    asset_id = str(
        item.get("provider_asset_id") or ""
    ).strip()

    keys = set()

    if provider and asset_id:
        keys.add(f"asset:{provider}:{asset_id}")

    for field in ("source_url", "image_url"):

        url = str(item.get(field) or "").strip()

        if url:
            canonical = _canonical_image_url(url)

            if canonical:
                keys.add(f"{field}:{canonical}")

    return keys


def connect_history(path=None):

    path = Path(path or HISTORY_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path, timeout=15)

    conn.execute("PRAGMA journal_mode=WAL")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS downloaded_assets (
            asset_key TEXT PRIMARY KEY,
            image_id INTEGER NOT NULL,
            sha256 TEXT,
            desktop_path TEXT,
            downloaded_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()

    return conn


def record_download(item, result, path=None):

    if result.get("status") not in {"imported", "duplicate"}:
        raise ValueError("Only successful local imports can be recorded.")

    keys = asset_keys(item)

    if not keys:
        raise ValueError("No external asset identity available.")

    conn = connect_history(path)

    try:
        with conn:

            conn.executemany("""
                INSERT INTO downloaded_assets (
                    asset_key,
                    image_id,
                    sha256,
                    desktop_path
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(asset_key) DO UPDATE SET
                    desktop_path = excluded.desktop_path
                WHERE
                    downloaded_assets.image_id = excluded.image_id
                    AND downloaded_assets.sha256 = excluded.sha256
                    AND (
                        downloaded_assets.desktop_path IS NULL
                        OR downloaded_assets.desktop_path = ''
                    )
                    AND excluded.desktop_path IS NOT NULL
                    AND excluded.desktop_path != ''
            """, [
                (
                    key,
                    int(result["image_id"]),
                    result.get("sha256", ""),
                    result.get("desktop_path"),
                )
                for key in keys
            ])

    finally:
        conn.close()


def exclude_downloaded_assets(results, path=None):

    conn = connect_history(path)

    try:
        known_keys = {
            row[0]
            for row in conn.execute(
                "SELECT asset_key FROM downloaded_assets"
            )
        }

    finally:
        conn.close()

    return [
        item for item in results
        if not asset_keys(item).intersection(known_keys)
    ]
