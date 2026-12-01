import json
import random
import time
import os
import sys

from pathlib import Path

import torch
import open_clip
from PIL import Image

from fingerprint_cache import resolve_image_path
from duplicate_detection import (
    classify_images,
    pixel_alignment_similarity,
)

PROJECT = Path.cwd()
ROOT = PROJECT / "VectorForge"

sys.path.insert(0, str(ROOT / "bindings/python"))

os.environ["VECTORFORGE_LIB"] = str(
    ROOT / "build/libvectorforge.so"
)

import vectorforge as vf

torch.set_num_threads(2)
random.seed(73)

mapping = json.loads(
    Path("image_ids.json").read_text()
)

id_to_key = {
    int(value): key
    for key, value in mapping.items()
}

groups = {
    "personal_external": [],
    "coco": [],
    "visual_genome": [],
}

for key in sorted(mapping):
    group = key.split("/", 1)[0] if "/" in key else "personal_external"

    if group in groups:
        groups[group].append(key)

print("Loading CLIP model...", flush=True)

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k",
    device="cpu",
)

model.eval()

records = []
seen = set()
started = time.perf_counter()

with vf.Collection(
    dim=512,
    metric="cosine",
    path=str(PROJECT / "data/images"),
) as db:

    for group, keys in groups.items():

        print("\nDATASET:", group, flush=True)

        for index, key in enumerate(
            random.sample(keys, 10), 1
        ):

            with Image.open(resolve_image_path(key)) as img:
                original = img.convert("RGB")

            with torch.no_grad():
                tensor = preprocess(original).unsqueeze(0)
                vector = model.encode_image(tensor)
                vector = vector / vector.norm(
                    dim=-1, keepdim=True
                )

            vector = vector.squeeze(0).numpy()

            neighbors = db.search(vector, k=6)

            count = 0

            for neighbor in neighbors:

                candidate_id = int(neighbor[0])

                if candidate_id == int(mapping[key]):
                    continue

                candidate_key = id_to_key.get(candidate_id)

                if candidate_key is None:
                    continue

                pair = tuple(sorted([key, candidate_key]))

                if pair in seen:
                    continue

                seen.add(pair)

                with Image.open(
                    resolve_image_path(candidate_key)
                ) as img:
                    candidate = img.convert("RGB")

                classification = classify_images(
                    original, candidate
                )

                alignment = pixel_alignment_similarity(
                    original, candidate
                )

                record = {
                    "dataset": group,
                    "original": key,
                    "candidate": candidate_key,
                    "cosine_distance": float(neighbor[1]),
                    "classification": classification,
                    "alignment": alignment,
                    "manual_label": None,
                }

                records.append(record)

                if alignment is not None:
                    print(
                        "\nALIGNED PAIR:",
                        key,
                        candidate_key,
                        alignment["pixel_similarity"],
                        flush=True
                    )

                count += 1

                if count >= 3:
                    break

            print(
                f"Completed {index}/10 images",
                flush=True
            )

print("\n" + "=" * 60)
print("HARD-NEGATIVE CANDIDATE RESULTS")
print("=" * 60)

print("Total pairs:", len(records))

aligned = [
    r for r in records
    if r["alignment"] is not None
]

print("Successful alignments:", len(aligned))

print("No reliable alignment:",
      len(records) - len(aligned))

for threshold in [0.95, 0.97, 0.98, 0.99]:

    passed = [
        r for r in aligned
        if r["alignment"]["pixel_similarity"] >= threshold
    ]

    print(f"Threshold {threshold}: {len(passed)} pairs")

print("\nClassification counts:")

from collections import Counter

counts = Counter(
    r["classification"]["classification"]
    for r in records
)

for name, count in counts.items():
    print(name, ":", count)

print("\nRuntime:",
      round(time.perf_counter() - started, 2),
      "seconds")

Path("hard_negative_benchmark.json").write_text(
    json.dumps(records, indent=2)
)

print("\nReport saved: hard_negative_benchmark.json")
