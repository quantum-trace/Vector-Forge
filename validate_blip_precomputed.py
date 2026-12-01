import json
import random
import time
import statistics

from pathlib import Path

import torch
import numpy as np

from PIL import Image, ImageOps

from relevance_engine import RelevanceEngine
from fingerprint_cache import resolve_image_path

from blip_feature_cache import (
    image_fingerprint,
    load_feature,
    cache_stats,
)

torch.set_num_threads(12)
torch.set_num_interop_threads(1)

mapping = json.loads(
    Path("image_ids.json").read_text()
)

rng = random.Random(2027)

groups = {
    "local": [],
    "coco": [],
    "visual_genome": [],
}

for key in mapping:

    path = Path(resolve_image_path(key))

    if "visual_genome" in path.parts:
        groups["visual_genome"].append(key)

    elif "coco" in path.parts:
        groups["coco"].append(key)

    else:
        groups["local"].append(key)

selected = []

for name, keys in groups.items():

    sample = rng.sample(
        keys, min(8, len(keys))
    )

    selected.extend(sample)

    print(name, "sample size:", len(sample))

images = []

for key in selected:

    with Image.open(resolve_image_path(key)) as source:

        images.append(
            ImageOps.exif_transpose(
                source
            ).convert("RGB")
        )

queries = [
    "a cat",
    "a dog barking",
    "a person riding a bicycle",
    "a cat on a sofa",
    "a sofa on a cat",
    "two people standing beside a car",
    "a red flower",
    "a basket of flowers",
]

engine = RelevanceEngine()
engine.load()

print("\n===== WARMUP =====")

engine.score_batch(
    images[:2],
    queries[0],
    batch_size=2
)


def optimized_score(images, query):

    scores = []

    for start in range(0, len(images), 2):

        batch = images[start:start+2]

        arrays = []

        for image in batch:

            fingerprint = image_fingerprint(image)

            feature = load_feature(fingerprint)

            if feature is None:
                raise RuntimeError(
                    "Missing or invalid feature"
                )

            arrays.append(
                torch.from_numpy(feature)
            )

        embeddings = torch.stack(arrays)

        inputs = engine.processor.tokenizer(
            [query.strip()] * len(batch),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=35
        )

        image_atts = torch.ones(
            embeddings.size()[:-1],
            dtype=torch.long
        )

        with torch.inference_mode():

            output = engine.model.text_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                encoder_hidden_states=embeddings,
                encoder_attention_mask=image_atts
            )

            logits = engine.model.itm_head(
                output.last_hidden_state[:, 0, :]
            )

            probabilities = torch.softmax(
                logits.float(), dim=-1
            )[:, 1]

        scores.extend(
            probabilities.cpu().tolist()
        )

    return scores


optimized_score(images[:2], queries[0])

results = []

print("\n===== VALIDATION =====")

for query in queries:

    started = time.perf_counter()

    original = engine.score_batch(
        images,
        query,
        batch_size=2
    )

    normal_seconds = (
        time.perf_counter() - started
    )

    started = time.perf_counter()

    optimized = optimized_score(
        images, query
    )

    optimized_seconds = (
        time.perf_counter() - started
    )

    original = np.asarray(original)
    optimized = np.asarray(optimized)

    difference = float(
        np.max(np.abs(original - optimized))
    )

    matched = int(np.sum(
        (original >= 0.35)
        ==
        (optimized >= 0.35)
    ))

    ranking_matches = bool(
        np.array_equal(
            np.argsort(-original, kind="stable"),
            np.argsort(-optimized, kind="stable")
        )
    )

    result = {
        "query": query,
        "normal_seconds": round(normal_seconds, 4),
        "optimized_seconds": round(optimized_seconds, 4),
        "speedup": round(
            normal_seconds / optimized_seconds, 3
        ),
        "max_score_difference": difference,
        "matching_decisions": matched,
        "total_decisions": len(images),
        "blip_ranking_matches": ranking_matches,
    }

    results.append(result)

    print(result, flush=True)

normal_median = statistics.median(
    r["normal_seconds"] for r in results
)

optimized_median = statistics.median(
    r["optimized_seconds"] for r in results
)

report = {
    "tested_images": len(images),
    "tested_queries": len(queries),
    "total_pairs": len(images) * len(queries),
    "matching_decisions": sum(
        r["matching_decisions"] for r in results
    ),
    "matching_rankings": sum(
        r["blip_ranking_matches"] for r in results
    ),
    "maximum_score_difference": max(
        r["max_score_difference"] for r in results
    ),
    "normal_median_seconds": normal_median,
    "optimized_median_seconds": optimized_median,
    "median_time_speedup": (
        normal_median / optimized_median
    ),
    "estimated_40_image_seconds": (
        optimized_median * 40 / len(images)
    ),
    "cache": cache_stats(),
    "results": results,
}

Path(
    "blip_precomputed_validation.json"
).write_text(
    json.dumps(report, indent=2)
)

print("\n===== FINAL SUMMARY =====")

for key, value in report.items():

    if key != "results":
        print(key, ":", value)
