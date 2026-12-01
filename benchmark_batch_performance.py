import os
import json
import time
import resource
import statistics
from pathlib import Path

import torch
from PIL import Image
from relevance_engine import RelevanceEngine

threads = int(os.environ.get("OMP_NUM_THREADS", "6"))

torch.set_num_threads(threads)
torch.set_num_interop_threads(1)

prefixes = [
    "1943725b",
    "de11be63",
    "64c4ea49",
    "22e039c3",
    "181b4237",
    "6d2c01b6",
    "046dbbbd",
    "41847d5e",
]

images = []

for prefix in prefixes:
    path = next(
        Path("images").glob(
            f"external_{prefix}*.jpg"
        )
    )

    with Image.open(path) as source:
        images.append(source.convert("RGB"))

query = "a dog barking"

engine = RelevanceEngine(
    local_files_only=True
)

print("Loading BLIP...", flush=True)

started = time.perf_counter()
engine.load()

print(
    "Model load seconds:",
    round(time.perf_counter() - started, 3),
    flush=True
)

baseline = None
results = []

for batch_size in [2, 4, 8]:

    print(
        f"\nTesting batch size {batch_size}",
        flush=True
    )

    engine.score_batch(
        images[:batch_size],
        query,
        batch_size=batch_size
    )

    timings = []
    score_runs = []

    for repeat in range(3):

        started = time.perf_counter()

        scores = engine.score_batch(
            images,
            query,
            batch_size=batch_size
        )

        elapsed = time.perf_counter() - started

        timings.append(elapsed)
        score_runs.append(scores)

        print(
            f"Run {repeat + 1}: "
            f"{elapsed:.3f} seconds",
            flush=True
        )

    if baseline is None:
        baseline = score_runs[0]

    difference = max(
        abs(a - b)
        for scores in score_runs
        for a, b in zip(scores, baseline)
    )

    decisions_match = all(
        (a >= engine.threshold) ==
        (b >= engine.threshold)
        for scores in score_runs
        for a, b in zip(scores, baseline)
    )

    median = statistics.median(timings)

    result = {
        "threads": threads,
        "batch_size": batch_size,
        "images": len(images),
        "median_seconds": round(median, 4),
        "seconds_per_image": round(
            median / len(images), 4
        ),
        "images_per_second": round(
            len(images) / median, 4
        ),
        "estimated_40_image_seconds": round(
            median * 40 / len(images), 3
        ),
        "process_peak_memory_mb": round(
            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss / 1024, 2
        ),
        "max_score_difference": difference,
        "decisions_match": decisions_match,
        "scores": score_runs[0],
    }

    results.append(result)

    print(
        json.dumps(result, indent=2),
        flush=True
    )

output = Path(
    f"batch_performance_threads_{threads}.json"
)

output.write_text(
    json.dumps(results, indent=2)
)

print("\n===== FINAL COMPARISON =====")

for result in results:
    print(
        "Batch:", result["batch_size"],
        "| Seconds:", result["median_seconds"],
        "| Estimated 40 images:",
        result["estimated_40_image_seconds"],
        "| Decisions match:",
        result["decisions_match"]
    )

print("Saved:", output)
