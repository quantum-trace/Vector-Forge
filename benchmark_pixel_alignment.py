import json
import time
from pathlib import Path
from io import BytesIO
from collections import defaultdict

from PIL import Image
from duplicate_detection import pixel_alignment_similarity
from fingerprint_cache import resolve_image_path

records = json.loads(
    Path("crop_classifier_benchmark.json").read_text()
)

results = []
scores = defaultdict(list)
started = time.perf_counter()

for record in records:

    variation = record["test"]

    if variation not in {
        "resized",
        "recompressed",
        "minor_crop",
        "major_crop"
    }:
        continue

    dataset = record["dataset"]
    filename = record["image"]

    key = (
        filename
        if dataset == "personal_external"
        else f"{dataset}/{filename}"
    )

    with Image.open(resolve_image_path(key)) as source:
        original = source.convert("RGB")

    w, h = original.size

    if variation == "resized":
        candidate = original.resize((
            max(1, w // 2),
            max(1, h // 2)
        ))

    elif variation == "recompressed":
        buffer = BytesIO()
        original.save(buffer, format="JPEG", quality=35)
        buffer.seek(0)
        candidate = Image.open(buffer).convert("RGB")

    elif variation == "minor_crop":
        candidate = original.crop((
            int(w * 0.03), int(h * 0.03),
            int(w * 0.97), int(h * 0.97)
        ))

    else:
        candidate = original.crop((
            int(w * 0.25), int(h * 0.25),
            int(w * 0.75), int(h * 0.75)
        ))

    result = pixel_alignment_similarity(
        original, candidate
    )

    score = (
        result["pixel_similarity"]
        if result is not None else None
    )

    scores[variation].append(score)

    results.append({
        "dataset": dataset,
        "image": key,
        "variation": variation,
        "alignment": result,
    })

    if result is None:
        print("ALIGNMENT FAILED:", key, variation)

    elif score < 0.97:
        print("LOW SCORE:", key, variation, score)

    if len(results) % 10 == 0:
        print("Completed:", len(results), flush=True)

print("\n" + "=" * 60)
print("PIXEL ALIGNMENT BENCHMARK RESULTS")
print("=" * 60)

print("Total comparisons:", len(results))

for variation, values in scores.items():

    valid = [v for v in values if v is not None]

    print("\nVARIATION:", variation)
    print("Total:", len(values))
    print("Successful alignments:", len(valid))

    if valid:
        print("Minimum similarity:", round(min(valid), 6))
        print("Maximum similarity:", round(max(valid), 6))
        print("Average similarity:",
              round(sum(valid) / len(valid), 6))

    for threshold in [0.95, 0.97, 0.98, 0.99]:

        passed = sum(
            v is not None and v >= threshold
            for v in values
        )

        print(f"Threshold {threshold}: {passed}/{len(values)}")

print("\nRuntime:",
      round(time.perf_counter() - started, 2),
      "seconds")

Path("pixel_alignment_benchmark.json").write_text(
    json.dumps(results, indent=2)
)

print("\nReport saved: pixel_alignment_benchmark.json")
