#!/usr/bin/env python3

import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import requests
import torch
from PIL import Image
from transformers import BlipForImageTextRetrieval, BlipProcessor

ROOT = Path("calibration_output/benchmark_v2")
CANDIDATES = ROOT / "candidates"
OUTPUT_DIR = ROOT / "scores"
OUTPUT_FILE = OUTPUT_DIR / "blip_itm_scores.json"

MODEL_ID = "Salesforce/blip-itm-base-coco"
USER_AGENT = "VectorForgeResearch/1.0"
DEVICE = "cpu"


def validate_dataset():
    queries = json.loads((ROOT / "queries.json").read_text())

    if len(queries) != 20:
        raise ValueError("Expected exactly 20 queries")

    dataset = []
    totals = Counter()
    fingerprint = hashlib.sha256()

    fingerprint.update((ROOT / "queries.json").read_bytes())

    for query in queries:
        qid = query["id"]
        folder = CANDIDATES / f"query_{qid:02d}"

        cp = folder / "candidates.json"
        lp = folder / "reviewed_labels.json"

        cb = cp.read_bytes()
        lb = lp.read_bytes()

        fingerprint.update(cb)
        fingerprint.update(lb)

        candidates = json.loads(cb)
        labels = json.loads(lb)

        if len(candidates) != 20 or len(labels) != 20:
            raise ValueError(f"Query {qid}: expected 20 candidates and labels")

        cmap = {x["rank"]: x for x in candidates}
        lmap = {x["rank"]: x["label"] for x in labels}

        if len(cmap) != 20 or len(lmap) != 20:
            raise ValueError(f"Query {qid}: duplicate ranks")

        if set(cmap) != set(lmap):
            raise ValueError(f"Query {qid}: candidate-label rank mismatch")

        for rank in sorted(cmap):
            item = cmap[rank]
            label = lmap[rank]

            if label not in {"R", "P", "I"}:
                raise ValueError(f"Query {qid}: invalid label {label}")

            if not item.get("thumbnail") or not item.get("image_url"):
                raise ValueError(f"Query {qid}, rank {rank}: missing URL")

            totals[label] += 1

            dataset.append({
                **item,
                "query_id": qid,
                "query": query["query"],
                "category": query["category"],
                "label": label,
            })

    if len(dataset) != 400:
        raise ValueError(f"Expected 400 pairs, got {len(dataset)}")

    if dict(totals) != {"R": 139, "P": 203, "I": 58}:
        raise ValueError(f"Unexpected label distribution: {dict(totals)}")

    return dataset, queries, fingerprint.hexdigest(), totals


def load_model():
    processor = BlipProcessor.from_pretrained(
        MODEL_ID,
        use_fast=False,
    )

    model = BlipForImageTextRetrieval.from_pretrained(MODEL_ID)
    model.to(DEVICE)
    model.eval()

    return processor, model


def download_image(session, url):
    last_error = None

    for attempt in range(1, 4):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()

            if not response.headers.get("Content-Type", "").lower().startswith("image/"):
                raise ValueError("URL did not return image content")

            image = Image.open(BytesIO(response.content))
            image.load()
            return image.convert("RGB")

        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(attempt)

    raise RuntimeError(f"Download failed: {last_error}")


def score_image(item, session, processor, model):
    image = download_image(session, item["thumbnail"])

    start = time.perf_counter()

    inputs = processor(
        images=image,
        text=item["query"],
        return_tensors="pt",
        padding=True,
    )

    with torch.inference_mode():
        output = model(**inputs)
        probabilities = torch.softmax(output.itm_score.float(), dim=-1)

    score = probabilities[0, 1].item()

    if not 0 <= score <= 1:
        raise ValueError(f"Invalid probability: {score}")

    return score, time.perf_counter() - start


def save_exclusive(data):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        raise FileExistsError(f"Output already exists: {OUTPUT_FILE}")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=OUTPUT_DIR,
            suffix=".tmp",
            delete=False,
        ) as f:
            temp_path = Path(f.name)
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        # Hard link creates the destination only if it does not exist.
        os.link(temp_path, OUTPUT_FILE)

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def main():
    if OUTPUT_FILE.exists():
        raise SystemExit(f"STOP: Output already exists: {OUTPUT_FILE}")

    started = time.perf_counter()

    print("Validating Benchmark V2...")
    dataset, queries, fingerprint, totals = validate_dataset()

    print("Candidates:", len(dataset))
    print("Queries:", len(queries))
    print("Labels:", dict(totals))
    print("Dataset SHA-256:", fingerprint)

    print("\nLoading BLIP ITM...")
    load_started = time.perf_counter()
    processor, model = load_model()
    load_seconds = time.perf_counter() - load_started

    print(f"Model loaded in {load_seconds:.2f}s")
    print("Device:", DEVICE)

    results = []
    failures = []
    inference_times = []

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    try:
        for index, item in enumerate(dataset, 1):
            print(
                f"[{index}/400] Q{item['query_id']:02d} "
                f"Rank {item['rank']:02d}: {item['title'][:45]}",
                flush=True,
            )

            try:
                score, duration = score_image(
                    item, session, processor, model
                )

                inference_times.append(duration)

                results.append({
                    "query_id": item["query_id"],
                    "query": item["query"],
                    "category": item["category"],
                    "title": item["title"],
                    "label": item["label"],
                    "clip_rank": item["rank"],
                    "clip_similarity": item["clip_similarity"],
                    "blip_match_probability": score,
                    "inference_seconds": duration,
                    "thumbnail": item["thumbnail"],
                    "image_url": item["image_url"],
                    "source_url": item["source_url"],
                })

                print(f"    BLIP: {score:.6f}")

            except Exception as exc:
                failures.append({
                    "query_id": item["query_id"],
                    "candidate_rank": item["rank"],
                    "title": item["title"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                print("    FAILED:", exc)

    finally:
        session.close()

    # Rank successful candidates independently within each query.
    for query in queries:
        group = [
            r for r in results
            if r["query_id"] == query["id"]
        ]

        group.sort(
            key=lambda r: (
                -r["blip_match_probability"],
                r["clip_rank"],
            )
        )

        for rank, result in enumerate(group, 1):
            result["blip_rank"] = rank

    results.sort(key=lambda r: (r["query_id"], r["blip_rank"]))

    elapsed = time.perf_counter() - started

    output = {
        "benchmark": "VectorForge Benchmark V2",
        "method": "BLIP ITM",
        "model": MODEL_ID,
        "device": DEVICE,
        "processor": "BlipProcessor slow",
        "positive_class_index": 1,
        "probability_method": "softmax(itm_score)[1]",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": fingerprint,
        "expected_pairs": 400,
        "successful_pairs": len(results),
        "failed_pairs": len(failures),
        "ground_truth_distribution": dict(totals),
        "model_load_seconds": load_seconds,
        "total_elapsed_seconds": elapsed,
        "mean_inference_seconds": (
            sum(inference_times) / len(inference_times)
            if inference_times else None
        ),
        "successful_images_per_second": (
            len(results) / elapsed if elapsed else None
        ),
        "results": results,
        "failures": failures,
    }

    save_exclusive(output)

    print("\n========== BENCHMARK SUMMARY ==========")
    print("Expected:", 400)
    print("Successful:", len(results))
    print("Failed:", len(failures))
    print(f"Elapsed: {elapsed:.2f}s")
    print("Saved:", OUTPUT_FILE)

    if failures:
        raise SystemExit(
            "PARTIAL RUN: inspect failures before model comparison."
        )

    print("ALL 400 CANDIDATES SCORED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
