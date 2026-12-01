import random
import time
import json

from pathlib import Path
from collections import Counter
from PIL import Image
from io import BytesIO
from duplicate_detection import classify_images

random.seed(42)

PROJECT = Path.cwd()

groups = {
    "personal_external": PROJECT / "images",
    "coco": PROJECT / "datasets/coco/images",
    "visual_genome": PROJECT / "datasets/visual_genome/images",
}

extensions = {".jpg", ".jpeg", ".png", ".webp"}

records = []
confusion = Counter()
started = time.perf_counter()

for group, folder in groups.items():

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in extensions
    )

    selected = random.sample(files, 10)

    print(f"\nDATASET: {group}", flush=True)

    for i, path in enumerate(selected):

        with Image.open(path) as img:
            original = img.convert("RGB")

        w, h = original.size

        resized = original.resize((
            max(1, w // 2),
            max(1, h // 2)
        ))

        buffer = BytesIO()
        original.save(buffer, format="JPEG", quality=35)
        buffer.seek(0)
        compressed = Image.open(buffer).convert("RGB")

        minor_crop = original.crop((
            int(w * 0.03),
            int(h * 0.03),
            int(w * 0.97),
            int(h * 0.97)
        ))

        major_crop = original.crop((
            int(w * 0.25),
            int(h * 0.25),
            int(w * 0.75),
            int(h * 0.75)
        ))

        with Image.open(selected[(i + 1) % 10]) as img:
            different = img.convert("RGB")

        tests = [
            ("identical", original, "full_duplicate_candidate"),
            ("resized", resized, "full_duplicate_candidate"),
            ("recompressed", compressed, "full_duplicate_candidate"),
            ("minor_crop", minor_crop, "minor_crop"),
            ("major_crop", major_crop, "significant_crop"),
            ("random_negative", different, "distinct_or_uncertain"),
        ]

        for name, candidate, expected in tests:

            start = time.perf_counter()

            result = classify_images(original, candidate)
            actual = result["classification"]

            elapsed = time.perf_counter() - start

            confusion[(expected, actual)] += 1

            records.append({
                "dataset": group,
                "image": path.name,
                "test": name,
                "expected": expected,
                "actual": actual,
                "passed": actual == expected,
                "seconds": round(elapsed, 4),
                "details": result,
            })

            if actual != expected:
                print(
                    f"MISMATCH: {path.name} | {name} | "
                    f"Expected: {expected} | Actual: {actual}",
                    flush=True
                )

        print(
            f"Completed {i + 1}/10 images",
            flush=True
        )

total = len(records)
passed = sum(r["passed"] for r in records)

print("\n" + "=" * 60)
print("FINAL BENCHMARK RESULTS")
print("=" * 60)

print("Total comparisons:", total)
print("Passed:", passed)
print("Failed:", total - passed)
print("Agreement (%):", round(100 * passed / total, 2))

print(
    "Average comparison time:",
    round(sum(r["seconds"] for r in records) / total, 4),
    "seconds"
)

print(
    "Total runtime:",
    round(time.perf_counter() - started, 2),
    "seconds"
)

print("\nCLASSIFICATION BREAKDOWN")

for (expected, actual), count in sorted(confusion.items()):
    print(f"{expected} -> {actual}: {count}")

Path("crop_classifier_benchmark.json").write_text(
    json.dumps(records, indent=2)
)

print("\nReport saved: crop_classifier_benchmark.json")
