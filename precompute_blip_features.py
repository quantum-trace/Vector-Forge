"""Resumable BLIP visual feature precomputation."""

import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

from relevance_engine import RelevanceEngine
from fingerprint_cache import resolve_image_path

from blip_feature_cache import (
    image_fingerprint,
    load_feature,
    save_feature,
    cache_stats,
)

torch.set_num_threads(12)
torch.set_num_interop_threads(1)

BATCH_SIZE = 2

mapping = json.loads(
    Path("image_ids.json").read_text()
)

total = len(mapping)

engine = RelevanceEngine()

processed = 0
generated = 0
skipped = 0
failed = []

pending = []
pending_hashes = set()

started = time.perf_counter()


def flush_batch():

    global generated

    if not pending:
        return

    images = [item[1] for item in pending]

    inputs = engine.processor(
        images=images,
        return_tensors="pt"
    )

    with torch.inference_mode():

        output = engine.model.vision_model(
            pixel_values=inputs["pixel_values"],
            interpolate_pos_encoding=False
        )

        features = output.last_hidden_state

    for item, feature in zip(pending, features):

        key, image, fingerprint = item

        save_feature(
            fingerprint,
            feature.cpu().numpy()
        )

        generated += 1

    pending.clear()
    pending_hashes.clear()


print("===== BLIP FEATURE PRECOMPUTATION =====")
print("Total mapped images:", total)
print("Batch size:", BATCH_SIZE)
print("CPU threads:", torch.get_num_threads())
print("Existing cache:", cache_stats())

print("\nLoading BLIP model...")

engine.load()

print("Model loaded successfully\n")

for key in mapping:

    try:

        path = resolve_image_path(key)

        if path is None:
            raise FileNotFoundError(key)

        with Image.open(path) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        fingerprint = image_fingerprint(image)

        existing = load_feature(fingerprint)

        if (
            existing is not None
            or fingerprint in pending_hashes
        ):

            skipped += 1

        else:

            pending.append(
                (key, image, fingerprint)
            )

            pending_hashes.add(fingerprint)

    except Exception as error:

        failed.append({
            "image": key,
            "error": str(error)
        })

        print("FAILED:", key, str(error))

    if len(pending) >= BATCH_SIZE:
        flush_batch()

    processed += 1

    if processed % 50 == 0:

        elapsed = time.perf_counter() - started

        rate = processed / max(elapsed, 0.001)

        remaining = (
            total - processed
        ) / max(rate, 0.001)

        print(
            f"[{processed}/{total}] "
            f"{processed / total * 100:.1f}% | "
            f"Generated: {generated} | "
            f"Skipped: {skipped} | "
            f"Failed: {len(failed)} | "
            f"Elapsed: {elapsed / 60:.2f} min | "
            f"ETA: {remaining / 60:.2f} min",
            flush=True
        )

flush_batch()

elapsed = time.perf_counter() - started

report = {
    "total_mapped": total,
    "processed": processed,
    "generated": generated,
    "skipped": skipped,
    "failed_count": len(failed),
    "failed_images": failed,
    "elapsed_seconds": elapsed,
    "cache": cache_stats(),
}

Path(
    "blip_precomputation_report.json"
).write_text(
    json.dumps(report, indent=2)
)

print("\n===== FINAL REPORT =====")
print(json.dumps(report, indent=2))

if failed:
    raise SystemExit(1)

print("\nPRECOMPUTATION COMPLETED")
