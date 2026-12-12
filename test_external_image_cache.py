import tempfile
import time

from pathlib import Path

import external_image_cache as cache

with tempfile.TemporaryDirectory() as tmp:

    cache.CACHE_PATH = (
        Path(tmp) / "test_cache.sqlite3"
    )

    key = cache.make_key(
        "https://example.com/image.jpg"
    )

    payload = b"test-image-bytes"

    assert cache.load_image(key) is None

    print("PASS: Cache miss")

    assert cache.save_image(key, payload)
    assert cache.load_image(key) == payload

    print("PASS: Exact byte preservation")

    assert cache.load_image(key) == payload

    print("PASS: Persistent database retrieval")

    assert key != cache.make_key(
        "https://example.com/image.jpg",
        "https://example.com/fallback.jpg",
    )

    assert key != cache.make_key(
        "https://example.com/image.jpg",
        referer="https://example.com",
    )

    print("PASS: Cache key isolation")

    conn = cache.connect_cache()

    with conn:

        conn.execute("""
            UPDATE external_images
            SET created_at = ?
            WHERE cache_key = ?
        """, (
            time.time() - cache.TTL_SECONDS - 1,
            key,
        ))

    conn.close()

    assert cache.load_image(key) is None

    print("PASS: Expired cache removal")

    assert cache.save_image(key, payload)

    conn = cache.connect_cache()

    with conn:

        conn.execute("""
            UPDATE external_images
            SET image_bytes = ?
            WHERE cache_key = ?
        """, (b"corrupted", key))

    conn.close()

    assert cache.load_image(key) is None

    print("PASS: Corruption detection")

    assert not cache.save_image(key, b"")

    print("PASS: Empty payload rejection")

    cache.MAX_CACHE_BYTES = 20

    assert cache.save_image("first", b"a" * 15)
    assert cache.save_image("second", b"b" * 15)

    assert cache.load_image("first") is None
    assert cache.load_image("second") == b"b" * 15

    print("PASS: Storage limit and eviction")

    print("ALL PERSISTENT CACHE TESTS PASSED")
