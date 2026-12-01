import json
import random
import time
import os
import sys

from pathlib import Path
from io import BytesIO

import numpy as np
import torch
import open_clip
from PIL import Image

from fingerprint_cache import resolve_image_path
from duplicate_detection import perceptual_hash
from duplicate_candidates import find_hybrid_candidates

PROJECT = Path.cwd()
ROOT = PROJECT / "VectorForge"

sys.path.insert(0, str(ROOT / "bindings/python"))
os.environ["VECTORFORGE_LIB"] = str(
    ROOT / "build/libvectorforge.so"
)

import vectorforge as vf

torch.set_num_threads(2)
random.seed(42)

mapping = json.loads(
    (PROJECT / "image_ids.json").read_text()
)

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
started = time.perf_counter()

with vf.Collection(
    dim=512,
    metric="cosine",
    path=str(PROJECT / "data/images"),
) as db:

    for group, keys in groups.items():

        print("\nDATASET:", group, flush=True)

        for index, key in enumerate(random.sample(keys, 10), 1):

            with Image.open(resolve_image_path(key)) as source:
                original = source.convert("RGB")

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
                int(w * 0.03), int(h * 0.03),
                int(w * 0.97), int(h * 0.97)
            ))

            major_crop = original.crop((
                int(w * 0.25), int(h * 0.25),
                int(w * 0.75), int(h * 0.75)
            ))

            tests = [
                ("resized", resized),
                ("recompressed", compressed),
                ("minor_crop", minor_crop),
                ("major_crop", major_crop),
            ]

            target_id = int(mapping[key])

            original_vector = np.asarray(
                db.get(target_id),
                dtype=np.float32,
            )

            assert original_vector.shape == (512,)

            original_vector /= np.linalg.norm(
                original_vector
            )


            for name, image in tests:

                start = time.perf_counter()
                phash = str(perceptual_hash(image))

                with torch.no_grad():
                    tensor = preprocess(image).unsqueeze(0)
                    vector = model.encode_image(tensor)
                    vector = vector / vector.norm(
                        dim=-1, keepdim=True
                    )

                vector = vector.squeeze(0).numpy()

                cosine_distance = float(np.clip(
                    1.0 - np.dot(
                        original_vector,
                        vector / np.linalg.norm(vector)
                    ),
                    0.0,
                    2.0,
                ))


                candidates = find_hybrid_candidates(
                    phash, vector, db, mapping,
                    hash_threshold=8,
                    hnsw_k=20,
                )

                match = next(
                    (item for item in candidates
                     if item["image_id"] == target_id),
                    None
                )

                sources = match["sources"] if match else []

                records.append({
                    "dataset": group,
                    "image": key,
                    "variation": name,
                    "cosine_distance": cosine_distance,

                    "phash_found": "phash" in sources,
                    "hnsw_found": "hnsw" in sources,
                    "hybrid_found": match is not None,
                    "candidate_count": len(candidates),
                    "seconds": round(
                        time.perf_counter() - start, 4
                    ),
                })

                if match is None:
                    print("MISSED:", key, name, flush=True)

            print(f"Completed {index}/10 images", flush=True)

print("\n" + "=" * 60)
print("HYBRID CANDIDATE BENCHMARK RESULTS")
print("=" * 60)

total = len(records)
print("Total comparisons:", total)

for method in ["phash", "hnsw", "hybrid"]:
    found = sum(r[f"{method}_found"] for r in records)
    print(
        f"{method.upper()}: {found}/{total} | "
        f"Recall: {100 * found / total:.2f}%"
    )

print("\nRESULTS BY VARIATION:")

for variation in [
    "resized", "recompressed", "minor_crop", "major_crop"
]:
    subset = [
        r for r in records
        if r["variation"] == variation
    ]

    print("\n", variation)

    for method in ["phash", "hnsw", "hybrid"]:
        found = sum(r[f"{method}_found"] for r in subset)
        print(f"  {method}: {found}/{len(subset)}")

print("\nAverage candidate count:",
      round(sum(r["candidate_count"] for r in records) / total, 2))

print("Average retrieval pipeline time:",
      round(sum(r["seconds"] for r in records) / total, 4),
      "seconds")

print("Total runtime:",
      round(time.perf_counter() - started, 2),
      "seconds")

Path("cosine_calibration_benchmark.json").write_text(
    json.dumps(records, indent=2)
)

print("\nReport saved: cosine_calibration_benchmark.json")


print("\nCOSINE DISTANCE DISTRIBUTION")
print("=" * 60)

for variation in [
    "resized",
    "recompressed",
    "minor_crop",
    "major_crop",
]:
    values = np.array([
        r["cosine_distance"]
        for r in records
        if r["variation"] == variation
    ])

    print("\nVariation:", variation)
    print("Minimum:", round(float(values.min()), 6))
    print("Maximum:", round(float(values.max()), 6))
    print("Mean:", round(float(values.mean()), 6))
    print("Median:", round(float(np.median(values)), 6))

print("\nTHRESHOLD RECALL ANALYSIS")
print("=" * 60)

for threshold in [
    0.05, 0.10, 0.15, 0.20,
    0.25, 0.30, 0.35, 0.40
]:
    print(f"\nThreshold: {threshold:.2f}")

    for variation in [
        "resized",
        "recompressed",
        "minor_crop",
        "major_crop",
    ]:
        subset = [
            r for r in records
            if r["variation"] == variation
        ]

        retained = sum(
            r["cosine_distance"] <= threshold
            for r in subset
        )

        print(
            f"  {variation}: "
            f"{retained}/{len(subset)} | "
            f"{100 * retained / len(subset):.2f}%"
        )
