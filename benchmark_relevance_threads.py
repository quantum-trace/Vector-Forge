import json
import os
import time
import resource
from pathlib import Path

import torch
from PIL import Image
from relevance_engine import RelevanceEngine

threads = int(os.environ["OMP_NUM_THREADS"])

torch.set_num_threads(threads)
torch.set_num_interop_threads(1)

print("\n========== THREAD CONFIGURATION ==========")
print("Intra-op threads:", torch.get_num_threads())
print("Inter-op threads:", torch.get_num_interop_threads())

engine = RelevanceEngine()

started = time.perf_counter()
engine.load()
load_seconds = time.perf_counter() - started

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
        Path("images").glob(f"external_{prefix}*.jpg")
    )

    with Image.open(path) as source:
        images.append(source.convert("RGB"))

query = "a dog barking"

print("Model loaded.")
print("Images:", len(images))
print("Batch size: 2")

print("Warming up...")

engine.score_batch(
    images[:2], query, batch_size=2
)

print("Starting timed inference...")

started = time.perf_counter()

scores = engine.score_batch(
    images, query, batch_size=2
)

elapsed = time.perf_counter() - started

baseline = json.loads(
    Path("relevance_batch_benchmark.json").read_text()
)["baseline_scores"]

max_difference = max(
    abs(a - b)
    for a, b in zip(scores, baseline)
)

decisions_match = all(
    (a >= engine.threshold) ==
    (b >= engine.threshold)
    for a, b in zip(scores, baseline)
)

result = {
    "threads": threads,
    "interop_threads": 1,
    "batch_size": 2,
    "image_count": len(images),
    "model_load_seconds": load_seconds,
    "inference_seconds": elapsed,
    "seconds_per_image": elapsed / len(images),
    "peak_memory_mb": resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024,
    "max_score_difference": max_difference,
    "decisions_match": decisions_match,
    "scores": scores,
}

print("\n========== RESULTS ==========")

for key, value in result.items():
    if key != "scores":
        print(key, ":", value)

output = Path(
    f"relevance_threads_{threads}.json"
)

output.write_text(
    json.dumps(result, indent=2)
)

print("Saved:", output)
