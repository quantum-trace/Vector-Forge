import json
import time

from fingerprint_cache import (
    connect_cache,
    resolve_image_path,
    calculate_fingerprint,
    MAPPING_PATH,
)

mapping = json.loads(MAPPING_PATH.read_text())

conn = connect_cache()

added = 0
updated = 0
skipped = 0
failed = 0

started = time.perf_counter()

print("Total images:", len(mapping), flush=True)

for i, (key, image_id) in enumerate(mapping.items(), 1):

    try:
        path = resolve_image_path(key)
        stat = path.stat()

        existing = conn.execute("""
            SELECT image_key, file_size, mtime_ns
            FROM fingerprints
            WHERE image_id = ?
        """, (image_id,)).fetchone()

        if existing == (
            key, stat.st_size, stat.st_mtime_ns
        ):
            skipped += 1

        else:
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
            """, (image_id, key, *fingerprint))

            if existing is None:
                added += 1
            else:
                updated += 1

    except Exception as error:
        failed += 1
        print(f"FAILED: {key}: {error}", flush=True)

    if i % 50 == 0 or i == len(mapping):
        conn.commit()

        print(
            f"Processed {i}/{len(mapping)} | "
            f"Added: {added} | "
            f"Updated: {updated} | "
            f"Skipped: {skipped} | "
            f"Failed: {failed}",
            flush=True
        )

conn.commit()

total = conn.execute(
    "SELECT COUNT(*) FROM fingerprints"
).fetchone()[0]

integrity = conn.execute(
    "PRAGMA integrity_check"
).fetchone()[0]

conn.close()

print("\n" + "=" * 60)
print("FINGERPRINT CACHE BUILD COMPLETE")
print("=" * 60)

print("Mapped images:", len(mapping))
print("Cached fingerprints:", total)
print("New fingerprints:", added)
print("Updated:", updated)
print("Skipped:", skipped)
print("Failed:", failed)
print("Database integrity:", integrity)
print("Runtime:", round(time.perf_counter() - started, 2), "seconds")
