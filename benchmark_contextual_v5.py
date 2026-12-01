import json
import time

from pathlib import Path
from collections import Counter

from nltk.corpus import wordnet as wn

from scene_graph_engine import SceneGraphEngine

from contextual_relationship_verifier_v5 import (
    ContextualRelationshipVerifier,
)

wn.ensure_loaded()

engine = SceneGraphEngine(
    "datasets/visual_genome/pilot/annotations/"
    "scene_graphs_1000.jsonl"
)

verifier = ContextualRelationshipVerifier()

output_dir = Path(
    "calibration_output/contextual_v5"
)

output_dir.mkdir(parents=True, exist_ok=True)

with open(
    "calibration_output/contextual_v4/all_results.json"
) as file:
    records = json.load(file)

graphs = {}
results = []
recovered = []
withheld = []
errors = []
timings = []

transitions = Counter()
recovery_counts = Counter()
relation_counts = Counter()

containment_changes = 0

start_all = time.perf_counter()

print("===== V4 VS V5 REGRESSION =====")
print("TOTAL RELATIONSHIPS:", len(records))

for index, row in enumerate(records, 1):

    try:

        image_id = row["image_id"]

        if image_id not in graphs:

            graph = engine.normalize_graph(
                engine.graphs[image_id]
            )

            graphs[image_id] = {
                obj["object_id"]: obj
                for obj in graph["objects"]
            }

        objects = graphs[image_id]

        subject = objects[row["subject_id"]]
        target = objects[row["target_id"]]

        start = time.perf_counter()

        result = verifier.verify(
            row["requested"],
            row["observed"],
            subject,
            target,
            reversed_direction=False,
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed)

        old = row["versions"]["V4"]["confirmed"]
        new = result["confirmed"]

        transitions[(old, new)] += 1

        record = {
            **row,
            "V5": {
                "confirmed": new,
                "reason": result["reason"],
                "semantic_recovery": (
                    result["semantic_recovery"]
                ),
                "milliseconds": elapsed,
            },
        }

        results.append(record)

        for side, evidence in (
            result["semantic_recovery"].items()
        ):

            if evidence is not None:
                recovery_counts[side] += 1

        if row["requested"] == "inside":

            if old != new:
                containment_changes += 1

        if not old and new:

            recovered.append(record)
            relation_counts[row["requested"]] += 1

        elif old and not new:

            withheld.append(record)

    except Exception as exc:

        errors.append({
            "image_id": row["image_id"],
            "relationship_id": row["relationship_id"],
            "error": repr(exc),
        })

    if index % 2000 == 0:

        print(
            "PROGRESS:", index,
            "/", len(records),
            flush=True,
        )

print("\n===== CONFIRMATION COMPARISON =====")

v4_confirmed = sum(
    row["versions"]["V4"]["confirmed"]
    for row in results
)

v5_confirmed = sum(
    row["V5"]["confirmed"]
    for row in results
)

print("V4 CONFIRMED:", v4_confirmed)
print("V5 CONFIRMED:", v5_confirmed)

print("NEWLY CONFIRMED:", len(recovered))
print("NEWLY WITHHELD:", len(withheld))

print("\n===== TRANSITIONS =====")

for key, value in sorted(transitions.items()):
    print(key, ":", value)

print("\n===== RECOVERY DISTRIBUTION =====")

print("SEMANTIC RECOVERY:", dict(recovery_counts))
print("RECOVERED RELATIONS:", dict(relation_counts))

print("\n===== RECOVERED EXAMPLES =====")

for row in recovered[:25]:

    print(
        row["image_id"],
        "|", row["subject"],
        row["requested"],
        row["target"],
        "|", row["V5"]["reason"],
    )

print("\n===== SAFETY CHECK =====")

print(
    "CONTAINMENT DECISION CHANGES:",
    containment_changes,
)

print(
    "CONTAINMENT PRESERVATION:",
    "PASS" if containment_changes == 0 else "FAIL",
)

print("\n===== PERFORMANCE =====")

if timings:

    timings.sort()

    print(
        "AVERAGE MS:",
        round(sum(timings) / len(timings), 6),
    )

    print(
        "P95 MS:",
        round(
            timings[int(
                0.95 * (len(timings) - 1)
            )],
            6,
        ),
    )

    print("MAX MS:", round(max(timings), 6))

for filename, data in [
    ("all_results.json", results),
    ("newly_confirmed.json", recovered),
    ("newly_withheld.json", withheld),
    ("errors.json", errors),
]:

    with (output_dir / filename).open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

print("\n===== FINAL SUMMARY =====")

print("RELATIONSHIPS:", len(records))
print("SUCCESSFUL:", len(results))
print("ERRORS:", len(errors))
print("NEWLY CONFIRMED:", len(recovered))
print("NEWLY WITHHELD:", len(withheld))

print(
    "TOTAL SECONDS:",
    round(time.perf_counter() - start_all, 4),
)

if errors:
    print("FIRST FIVE ERRORS:", errors[:5])

if (
    not errors
    and len(results) == len(records)
    and containment_changes == 0
    and not withheld
):

    print("STEP 207D COMPLETE")

else:

    print("STEP 207D REQUIRES REVIEW")
