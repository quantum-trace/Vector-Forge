import json
import random

from pathlib import Path
from collections import defaultdict, Counter

from scene_vocabulary import (
    canonical_object,
    canonical_relation,
    object_matches,
)

SEED = 170
PER_CATEGORY = 5

rng = random.Random(SEED)

CATEGORIES = [
    "on",
    "sitting on",
    "standing on",
    "under",
    "holding",
    "riding",
    "wearing",
    "carrying",
    "behind",
    "above",
    "next to",
    "inside",
]

SYMMETRIC = {"next to", "near"}

ANNOTATIONS = Path(
    "datasets/visual_genome/pilot/annotations/"
    "scene_graphs_1000.jsonl"
)

IMAGE_ROOT = Path(
    "datasets/visual_genome/images"
)

OUTPUT = Path(
    "calibration_output/directional_benchmark"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

pools = defaultdict(list)
skipped = Counter()


def clean_object(obj):

    names = {
        canonical_object(name)
        for name in obj.get("names", [])
        if isinstance(name, str)
        and name.strip()
    }

    if len(names) != 1:
        return None

    name = next(iter(names))

    if not name:
        return None

    if name in {
        "object", "thing", "stuff",
        "something", "background",
        "image", "photo", "picture",
    }:
        return None

    if obj.get("w", 0) < 20:
        return None

    if obj.get("h", 0) < 20:
        return None

    return name


with ANNOTATIONS.open() as file:

    for line in file:

        graph = json.loads(line)

        image_id = graph["image_id"]

        image_path = IMAGE_ROOT / f"{image_id}.jpg"

        if not image_path.exists():
            skipped["missing_image"] += 1
            continue

        objects = {
            obj["object_id"]: clean_object(obj)
            for obj in graph.get("objects", [])
        }

        for rel in graph.get("relationships", []):

            predicate = canonical_relation(
                rel.get("predicate", "")
            )

            if predicate not in CATEGORIES:
                continue

            subject = objects.get(
                rel["subject_id"]
            )

            target = objects.get(
                rel["object_id"]
            )

            if not subject or not target:
                skipped["ambiguous_object"] += 1
                continue

            if (
                object_matches(subject, target)
                or object_matches(target, subject)
            ):
                skipped["overlapping_categories"] += 1
                continue

            pools[predicate].append({
                "image_id": image_id,
                "image_path": str(image_path),
                "subject": subject,
                "predicate": predicate,
                "object": target,
                "relationship_id": rel.get(
                    "relationship_id"
                ),
                "subject_id": rel["subject_id"],
                "object_id": rel["object_id"],
            })


selected = []
used_images = set()
used_triplets = set()

# Select rarer categories first.
ordered_categories = sorted(
    CATEGORIES,
    key=lambda category: len(pools[category])
)

for category in ordered_categories:

    candidates = pools[category].copy()

    rng.shuffle(candidates)

    count = 0

    for item in candidates:

        image_id = item["image_id"]

        triplet = (
            item["subject"],
            item["predicate"],
            item["object"],
        )

        if image_id in used_images:
            continue

        if triplet in used_triplets:
            continue

        selected.append(item)

        used_images.add(image_id)
        used_triplets.add(triplet)

        count += 1

        if count >= PER_CATEGORY:
            break


def make_query(subject, predicate, target, kind):

    return {
        "subject": subject,
        "predicate": predicate,
        "object": target,
        "query": f"{subject} {predicate} {target}",
        "candidate_type": kind,

        # Must be manually validated.
        "ground_truth": None,
    }


for index, item in enumerate(selected, start=1):

    subject = item["subject"]
    predicate = item["predicate"]
    target = item["object"]

    item["benchmark_id"] = index

    item["queries"] = [
        make_query(
            subject,
            predicate,
            target,
            "annotated_positive",
        ),
        make_query(
            target,
            predicate,
            subject,
            (
                "symmetric_positive"
                if predicate in SYMMETRIC
                else "reversed_candidate"
            ),
        ),
    ]

    alternatives = [
        name
        for name in [
            "cat", "dog", "elephant",
            "horse", "bird", "bicycle",
            "airplane", "car", "person",
            "umbrella", "chair",
        ]
        if not object_matches(name, subject)
        and not object_matches(subject, name)
        and not object_matches(name, target)
        and not object_matches(target, name)
    ]

    replacement = rng.choice(alternatives)

    item["queries"].append(
        make_query(
            replacement,
            predicate,
            target,
            "wrong_object_candidate",
        )
    )


output_path = OUTPUT / "benchmark_candidates.json"

output_path.write_text(
    json.dumps(
        {
            "seed": SEED,
            "validation_status": "pending",
            "images": selected,
        },
        indent=2,
    )
)

print("\n===== AVAILABLE CANDIDATES =====")

for category in CATEGORIES:
    print(category, ":", len(pools[category]))

print("\n===== SELECTED IMAGES =====")

counts = Counter(
    item["predicate"]
    for item in selected
)

for category in CATEGORIES:
    print(category, ":", counts[category])

print("\n===== BENCHMARK SUMMARY =====")

print("TOTAL IMAGES:", len(selected))

print("UNIQUE IMAGES:", len(used_images))

print("UNIQUE TRIPLETS:", len(used_triplets))

print(
    "TOTAL QUERY CANDIDATES:",
    sum(len(item["queries"]) for item in selected)
)

print("SKIPPED:", dict(skipped))

print("\n===== SELECTED RELATIONSHIPS =====")

for item in selected:

    print(
        item["benchmark_id"],
        "| Image:", item["image_id"],
        "|",
        item["subject"],
        item["predicate"],
        item["object"],
    )

print("\nSAVED TO:", output_path)

print("\nBENCHMARK GENERATION COMPLETE")
