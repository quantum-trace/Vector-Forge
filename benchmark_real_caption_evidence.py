import json
import time
from pathlib import Path

import torch

from PIL import Image

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
)

from caption_visual_evidence import (
    evaluate_caption_evidence,
)

from caption_relationship_extractor import get_nlp

MODEL = "Salesforce/blip-image-captioning-base"

BASE = Path(
    "calibration_output/directional_benchmark"
)

with (BASE / "benchmark_candidates.json").open() as f:
    benchmark = json.load(f)

images = benchmark["images"]

selected = []
seen_predicates = set()

# Include the known skiing failure first.

for row in images:

    if int(row["image_id"]) == 2387686:

        selected.append(row)

        seen_predicates.add(row["predicate"])

        break

# Select different relationship categories.

for row in images:

    predicate = row["predicate"]

    if predicate in seen_predicates:
        continue

    selected.append(row)

    seen_predicates.add(predicate)

    if len(selected) >= 12:
        break

print("SELECTED IMAGES:", len(selected))

torch.set_num_threads(8)

get_nlp()

started = time.perf_counter()

processor = BlipProcessor.from_pretrained(
    MODEL,
    local_files_only=True,
    use_fast=False,
)

model = BlipForConditionalGeneration.from_pretrained(
    MODEL,
    local_files_only=True,
).eval()

print(
    "MODEL LOAD SECONDS:",
    round(time.perf_counter() - started, 3),
)

results = []
timings = []

for index, row in enumerate(selected, 1):

    image_path = Path(row["image_path"])

    if not image_path.is_file():

        print("MISSING IMAGE:", image_path)

        continue

    with Image.open(image_path) as opened:

        image = opened.convert("RGB")

    started = time.perf_counter()

    inputs = processor(
        images=image,
        return_tensors="pt",
    )

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=1,
        )

    caption = processor.decode(
        output[0],
        skip_special_tokens=True,
    )

    elapsed = time.perf_counter() - started

    timings.append(elapsed)

    print("\n===== IMAGE", index, "=====")

    print("IMAGE ID:", row["image_id"])

    print("CAPTION:", caption)

    print("CAPTION SECONDS:", round(elapsed, 4))

    query_results = []

    for query in row["queries"]:

        evidence = evaluate_caption_evidence(
            query["subject"],
            query["predicate"],
            query["object"],
            caption,
        )

        print(
            "QUERY:", query["query"],
            "| STATUS:", evidence["status"],
            "| REASON:", evidence["reason"],
        )

        query_results.append({
            "query": query["query"],
            "candidate_type": query.get(
                "candidate_type"
            ),
            "evidence": evidence,
        })

    results.append({
        "image_id": row["image_id"],
        "image_path": str(image_path),
        "caption": caption,
        "caption_seconds": elapsed,
        "queries": query_results,
    })

destination = BASE / "real_caption_evidence.json"

with destination.open("w") as f:

    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\n===== FINAL SUMMARY =====")

print("SELECTED IMAGES:", len(selected))
print("PROCESSED IMAGES:", len(results))

if timings:

    print(
        "AVERAGE CAPTION SECONDS:",
        round(sum(timings) / len(timings), 4),
    )

    print(
        "MAX CAPTION SECONDS:",
        round(max(timings), 4),
    )

print("SAVED TO:", destination)

if results and len(results) == len(selected):

    print("STEP 210E COMPLETE")

else:

    print("STEP 210E INCOMPLETE")
