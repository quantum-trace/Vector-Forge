from pathlib import Path
from io import BytesIO
import json
import time
import os
import sys

import torch
import open_clip
from PIL import Image

from fingerprint_cache import resolve_image_path

PROJECT = Path.cwd()
ROOT = PROJECT / "VectorForge"

sys.path.insert(0, str(ROOT / "bindings/python"))

os.environ["VECTORFORGE_LIB"] = str(
    ROOT / "build/libvectorforge.so"
)

import vectorforge as vf

torch.set_num_threads(2)

mapping = json.loads(
    (PROJECT / "image_ids.json").read_text()
)

id_to_key = {
    int(value): key
    for key, value in mapping.items()
}


def load(prefix):
    key = next(
        key for key in mapping
        if key.startswith(f"external_{prefix}")
    )

    with Image.open(resolve_image_path(key)) as img:
        return key, img.convert("RGB")


original_key, original = load("1943725b")
cropped_key, cropped = load("de11be63")

w, h = original.size

resized = original.resize((w // 2, h // 2))

major_crop = original.crop((
    int(w * 0.25),
    int(h * 0.25),
    int(w * 0.75),
    int(h * 0.75)
))

buffer = BytesIO()
original.save(buffer, format="JPEG", quality=35)
buffer.seek(0)
compressed = Image.open(buffer).convert("RGB")

print("Loading CLIP model...", flush=True)

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k",
    device="cpu",
)

model.eval()

tests = [
    ("Original to cropped", original, cropped_key),
    ("Cropped to original", cropped, original_key),
    ("Resized to original", resized, original_key),
    ("Recompressed to original", compressed, original_key),
    ("Major crop to original", major_crop, original_key),
]

with vf.Collection(
    dim=512,
    metric="cosine",
    path=str(PROJECT / "data/images"),
) as db:

    for name, image, target_key in tests:

        print("\n" + "=" * 60)
        print("TEST:", name)

        start = time.perf_counter()

        with torch.no_grad():
            tensor = preprocess(image).unsqueeze(0)
            vector = model.encode_image(tensor)

            vector = vector / vector.norm(
                dim=-1, keepdim=True
            )

        vector = vector.squeeze(0).numpy()

        embedding_time = time.perf_counter() - start

        print(
            "Embedding time:",
            round(embedding_time * 1000, 2),
            "ms"
        )

        target_id = int(mapping[target_key])

        for k in [5, 10, 20, 50]:

            start = time.perf_counter()

            results = db.search(vector, k=k)

            search_time = time.perf_counter() - start

            rank = next(
                (
                    i for i, result in enumerate(results, 1)
                    if int(result[0]) == target_id
                ),
                None
            )

            print(
                f"Top {k} | "
                f"Found: {rank is not None} | "
                f"Rank: {rank} | "
                f"Search: {search_time * 1000:.2f} ms"
            )

            if rank is not None:
                print(
                    "Cosine distance:",
                    round(float(results[rank - 1][1]), 6)
                )

print("\nHNSW DUPLICATE BENCHMARK COMPLETE")
