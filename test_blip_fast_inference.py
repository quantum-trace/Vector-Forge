import json
import time
import random

from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from PIL import Image, ImageOps

from relevance_engine import RelevanceEngine
from fingerprint_cache import resolve_image_path

import blip_fast_inference as fast

torch.set_num_threads(12)
torch.set_num_interop_threads(1)

mapping = json.loads(
    Path("image_ids.json").read_text()
)

keys = random.Random(2028).sample(
    list(mapping), 8
)

images = []

for key in keys:

    with Image.open(resolve_image_path(key)) as source:

        images.append(
            ImageOps.exif_transpose(source).convert("RGB")
        )

engine = RelevanceEngine()
engine.load()

query = "a person standing beside a car"

engine.score_batch(
    images[:2], query, batch_size=2
)

started = time.perf_counter()

baseline = engine.score_batch(
    images,
    query,
    batch_size=2
)

print(
    "Original seconds:",
    time.perf_counter() - started
)

real_loader = fast.load_feature

fingerprints = [
    fast.image_fingerprint(image)
    for image in images
]

cases = {
    "all_hits": set(),
    "mixed_hits_misses": {
        fingerprints[1],
        fingerprints[4]
    },
    "all_misses": set(fingerprints),
}


for name, missing in cases.items():

    def simulated_loader(fingerprint):

        if fingerprint in missing:
            return None

        return real_loader(fingerprint)

    stats = {}

    started = time.perf_counter()

    with patch.object(
        fast,
        "load_feature",
        side_effect=simulated_loader
    ):

        scores = fast.score_batch_fast(
            engine,
            images,
            query,
            batch_size=2,
            stats=stats
        )

    elapsed = time.perf_counter() - started

    difference = float(np.max(
        np.abs(
            np.asarray(baseline)
            - np.asarray(scores)
        )
    ))

    decisions_match = bool(np.array_equal(
        np.asarray(baseline) >= 0.35,
        np.asarray(scores) >= 0.35
    ))

    ranking_match = bool(np.array_equal(
        np.argsort(-np.asarray(baseline), kind="stable"),
        np.argsort(-np.asarray(scores), kind="stable")
    ))

    print("\nCASE:", name)
    print("Seconds:", elapsed)
    print("Maximum difference:", difference)
    print("Decisions match:", decisions_match)
    print("Ranking matches:", ranking_match)
    print("Statistics:", stats)

    assert len(scores) == len(baseline)
    assert difference == 0.0
    assert decisions_match
    assert ranking_match

    expected_fallback = {
        "all_hits": 0,
        "mixed_hits_misses": 2,
        "all_misses": 4,
    }[name]

    assert stats["fallback_batches"] == expected_fallback

    print("PASS")


print("\n===== SINGLE IMAGE BATCH TEST =====")

baseline_single = engine.score_batch(
    images[:1],
    query,
    batch_size=2
)

fast_single = fast.score_batch_fast(
    engine,
    images[:1],
    query,
    batch_size=2
)

difference = abs(
    baseline_single[0] - fast_single[0]
)

print("Original:", baseline_single)
print("Optimized:", fast_single)
print("Difference:", difference)

assert difference == 0.0

print("\nALL ADAPTER TESTS PASSED")
