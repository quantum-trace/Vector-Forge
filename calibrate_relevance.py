import json
import random
from pathlib import Path
from collections import defaultdict, Counter

SOURCE = Path(
    "calibration_output/benchmark_v2/"
    "scores/blip_itm_scores.json"
)

rows = json.loads(SOURCE.read_text())["results"]

assert len(rows) == 400

rng = random.Random(42)

categories = defaultdict(set)

for row in rows:
    categories[row["category"]].add(row["query_id"])

calibration_ids = set()
validation_ids = set()

for category, ids in sorted(categories.items()):

    ids = sorted(ids)
    rng.shuffle(ids)

    n = max(1, round(len(ids) * 0.30))

    validation_ids.update(ids[:n])
    calibration_ids.update(ids[n:])

assert not calibration_ids & validation_ids

calibration = [
    r for r in rows
    if r["query_id"] in calibration_ids
]

validation = [
    r for r in rows
    if r["query_id"] in validation_ids
]

print("========== QUERY-LEVEL SPLIT ==========")

for name, subset in [
    ("Calibration", calibration),
    ("Validation", validation),
]:
    print(name)
    print("  Queries:", len({
        r["query_id"] for r in subset
    }))
    print("  Pairs:", len(subset))
    print("  Labels:", dict(Counter(
        r["label"] for r in subset
    )))


def evaluate(data, clip_threshold, blip_threshold):

    tp = fp = tn = fn = 0
    partial_accepted = irrelevant_accepted = 0

    for row in data:

        accepted = (
            row["clip_similarity"] >= clip_threshold
            and
            row["blip_match_probability"] >= blip_threshold
        )

        relevant = row["label"] == "R"

        if accepted and relevant:
            tp += 1

        elif accepted and not relevant:
            fp += 1

            if row["label"] == "P":
                partial_accepted += 1
            else:
                irrelevant_accepted += 1

        elif not accepted and relevant:
            fn += 1

        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    # F0.5 prioritizes precision over recall.
    f05 = (
        1.25 * precision * recall /
        (0.25 * precision + recall)
        if precision + recall else 0
    )

    return {
        "clip_threshold": clip_threshold,
        "blip_threshold": blip_threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f05": f05,
        "accepted": tp + fp,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "partial_accepted": partial_accepted,
        "irrelevant_accepted": irrelevant_accepted,
        "false_acceptance_rate":
            fp / (fp + tn) if fp + tn else 0,
    }


clip_thresholds = [
    round(i / 1000, 3)
    for i in range(180, 361, 5)
]

blip_thresholds = [
    round(i / 100, 2)
    for i in range(5, 100, 5)
] + [0.97, 0.98, 0.99]


methods = {
    "CLIP only": [
        (c, 0.0) for c in clip_thresholds
    ],
    "BLIP only": [
        (-1.0, b) for b in blip_thresholds
    ],
    "Combined": [
        (c, b)
        for c in clip_thresholds
        for b in blip_thresholds
    ],
}

report = {
    "calibration_query_ids": sorted(calibration_ids),
    "validation_query_ids": sorted(validation_ids),
    "methods": {},
}

for method, thresholds in methods.items():

    results = [
        evaluate(calibration, c, b)
        for c, b in thresholds
    ]

    # Prevent selecting a threshold that accepts
    # almost nothing simply to maximize precision.
    eligible = [
        r for r in results
        if r["recall"] >= 0.40
    ]

    eligible.sort(
        key=lambda r: (
            r["f05"],
            r["precision"],
            r["recall"],
        ),
        reverse=True,
    )

    print("\n" + "=" * 65)
    print("METHOD:", method)

    if not eligible:
        print("No configuration met minimum recall.")
        continue

    print("\nTop 5 calibration configurations:")

    for r in eligible[:5]:

        print(
            f"CLIP={r['clip_threshold']:.3f} "
            f"BLIP={r['blip_threshold']:.2f} "
            f"Precision={r['precision']:.4f} "
            f"Recall={r['recall']:.4f} "
            f"F0.5={r['f05']:.4f} "
            f"Accepted={r['accepted']} "
            f"Irrelevant={r['irrelevant_accepted']}"
        )

    best = eligible[0]

    held_out = evaluate(
        validation,
        best["clip_threshold"],
        best["blip_threshold"],
    )

    print("\nSelected calibration configuration:")
    print(json.dumps(best, indent=2))

    print("\nHeld-out validation results:")
    print(json.dumps(held_out, indent=2))

    report["methods"][method] = {
        "calibration": best,
        "validation": held_out,
        "top_configurations": eligible[:10],
    }

output = Path("relevance_calibration_report.json")

output.write_text(
    json.dumps(report, indent=2)
)

print("\nReport saved:", output)
