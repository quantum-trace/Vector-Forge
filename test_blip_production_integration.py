import os
import json
import time
import random
import sqlite3
import tempfile

from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from PIL import Image, ImageOps

import relevance_cache
from relevance_engine import RelevanceEngine
from fingerprint_cache import resolve_image_path

torch.set_num_threads(12)
torch.set_num_interop_threads(1)

mapping = json.loads(
    Path("image_ids.json").read_text()
)

keys = random.Random(2029).sample(
    list(mapping), 24
)

images = []

for key in keys:

    with Image.open(resolve_image_path(key)) as source:

        images.append(
            ImageOps.exif_transpose(source).convert("RGB")
        )

engine = RelevanceEngine()
engine.load()

queries = [
    "a cat",
    "a person riding a bicycle",
    "a basket of flowers",
]

engine.score_batch(
    images[:2],
    queries[0],
    batch_size=2
)


def run_mode(enabled, query):

    os.environ["VF_FAST_BLIP"] = str(int(enabled))

    with tempfile.TemporaryDirectory() as directory:

        db_path = Path(directory) / "scores.sqlite3"

        def temporary_connect():

            conn = sqlite3.connect(str(db_path))

            conn.execute("""
                CREATE TABLE IF NOT EXISTS relevance_scores (
                    image_hash TEXT NOT NULL,
                    query TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    score REAL NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (
                        image_hash,
                        query,
                        model_version
                    )
                )
            """)

            conn.commit()

            return conn

        with patch.object(
            relevance_cache,
            "connect_cache",
            side_effect=temporary_connect
        ):

            started = time.perf_counter()

            fresh = engine.score_batch_cached(
                images,
                query,
                batch_size=2
            )

            fresh_seconds = time.perf_counter() - started

            started = time.perf_counter()

            repeated = engine.score_batch_cached(
                images,
                query,
                batch_size=2
            )

            repeated_seconds = time.perf_counter() - started

    assert fresh["cache_hits"] == 0
    assert repeated["cache_hits"] == len(images)
    assert fresh["scores"] == repeated["scores"]

    return fresh, fresh_seconds, repeated_seconds


results = []

for query in queries:

    original, normal_time, normal_repeat = run_mode(
        False, query
    )

    optimized, fast_time, fast_repeat = run_mode(
        True, query
    )

    a = np.asarray(original["scores"])
    b = np.asarray(optimized["scores"])

    difference = float(np.max(np.abs(a - b)))

    decisions_match = bool(np.array_equal(
        a >= 0.35,
        b >= 0.35
    ))

    rankings_match = bool(np.array_equal(
        np.argsort(-a, kind="stable"),
        np.argsort(-b, kind="stable")
    ))

    result = {
        "query": query,
        "original_seconds": round(normal_time, 4),
        "optimized_seconds": round(fast_time, 4),
        "speedup": round(normal_time / fast_time, 3),
        "original_repeat_seconds": round(normal_repeat, 4),
        "optimized_repeat_seconds": round(fast_repeat, 4),
        "maximum_score_difference": difference,
        "decisions_match": decisions_match,
        "rankings_match": rankings_match,
        "original_inference_count": original["inference_count"],
        "optimized_inference_count": optimized["inference_count"],
    }

    print(result, flush=True)

    assert difference == 0.0
    assert decisions_match
    assert rankings_match

    assert (
        original["inference_count"]
        == optimized["inference_count"]
    )

    results.append(result)

Path("blip_production_integration_report.json").write_text(
    json.dumps(results, indent=2)
)

print("\nALL PRODUCTION INTEGRATION TESTS PASSED")
