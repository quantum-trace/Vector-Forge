import json
import random
import time

from pathlib import Path
from collections import Counter, defaultdict

from nltk.corpus import wordnet as wn

from scene_vocabulary import canonical_relation
from scene_graph_engine import SceneGraphEngine

from contextual_relationship_verifier import (
    verify_contextual_relationship,
)


class V1:

    @staticmethod
    def verify(
        requested,
        observed,
        subject,
        target,
        reversed_direction=False,
    ):

        return verify_contextual_relationship(
            requested,
            observed,
            subject,
            target,
            reversed_direction=reversed_direction,
        )


from contextual_relationship_verifier_v2 import (
    ContextualRelationshipVerifier as V2,
)

from contextual_relationship_verifier_v3 import (
    ContextualRelationshipVerifier as V3,
)

from contextual_relationship_verifier_v4 import (
    ContextualRelationshipVerifier as V4,
)


wn.ensure_loaded()

path = Path(
    "datasets/visual_genome/pilot/annotations/"
    "scene_graphs_1000.jsonl"
)

output_dir = Path(
    "calibration_output/contextual_v4"
)

output_dir.mkdir(parents=True, exist_ok=True)

scene_engine = SceneGraphEngine(path)

image_ids = sorted(scene_engine.graphs)

shuffled = list(image_ids)
random.Random(188).shuffle(shuffled)

test_ids = set(shuffled[:200])

versions = {
    "V1": V1(),
    "V2": V2(),
    "V3": V3(),
    "V4": V4(),
}

relations = {
    "inside",
    "on",
    "carrying",
    "holding",
    "riding",
    "wearing",
    "pulling",
    "pushing",
    "supporting",
    "under",
    "above",
    "below",
    "behind",
    "in front of",
    "next to",
    "near",
}

parents = {
    "walking in": "inside",
    "sitting on": "on",
    "standing on": "on",
    "lying on": "on",
    "walking on": "on",
    "resting on": "on",
    "perched on": "on",
    "sleeping on": "on",
}

records = []
errors = []
timings = defaultdict(list)

print("===== DATASET INFORMATION =====")
print("TOTAL IMAGES:", len(image_ids))
print("DEVELOPMENT IMAGES:", len(test_ids))

start_all = time.perf_counter()

for index, image_id in enumerate(image_ids, 1):

    raw = scene_engine.graphs[image_id]

    graph = scene_engine.normalize_graph(raw)

    objects = {
        item["object_id"]: item
        for item in graph["objects"]
    }

    for relationship in graph["relationships"]:

        observed = relationship["predicate"]

        canonical = canonical_relation(observed)

        requested = parents.get(
            canonical, canonical
        )

        if requested not in relations:
            continue

        subject = objects.get(
            relationship["subject_id"]
        )

        target = objects.get(
            relationship["object_id"]
        )

        if subject is None or target is None:
            continue

        record = {
            "image_id": image_id,
            "relationship_id": relationship.get(
                "relationship_id"
            ),
            "development_partition": (
                image_id in test_ids
            ),
            "subject": subject["primary_name"],
            "target": target["primary_name"],
            "subject_id": relationship["subject_id"],
            "target_id": relationship["object_id"],
            "requested": requested,
            "observed": observed,
            "versions": {},
        }

        for name, verifier in versions.items():

            start = time.perf_counter()

            try:

                result = verifier.verify(
                    requested,
                    observed,
                    subject,
                    target,
                    reversed_direction=False,
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                timings[name].append(elapsed)

                record["versions"][name] = {
                    "confirmed": result["confirmed"],
                    "reason": result["reason"],
                    "milliseconds": elapsed,
                }

            except Exception as exc:

                errors.append({
                    "image_id": image_id,
                    "version": name,
                    "relationship_id": (
                        relationship.get(
                            "relationship_id"
                        )
                    ),
                    "error": repr(exc),
                })

        records.append(record)

    if index % 100 == 0:

        print(
            "PROGRESS:",
            index,
            "/",
            len(image_ids),
            "| RELATIONSHIPS:",
            len(records),
            flush=True,
        )


def summarize(label, subset):

    print("\n=====", label, "=====")

    valid = [
        row for row in subset
        if len(row["versions"]) == 4
    ]

    print("TOTAL RELATIONSHIPS:", len(subset))
    print("COMPLETE COMPARISONS:", len(valid))

    for name in versions:

        confirmed = sum(
            row["versions"][name]["confirmed"]
            for row in valid
        )

        rate = (
            confirmed / len(valid)
            if valid else 0
        )

        print(
            name,
            "| CONFIRMED:", confirmed,
            "| WITHHELD:", len(valid) - confirmed,
            "| RATE:", round(rate * 100, 3),
        )

    print("\nPER-RELATION COMPARISON")

    for relation in sorted(relations):

        rows = [
            row for row in valid
            if row["requested"] == relation
        ]

        if not rows:
            continue

        counts = {
            name: sum(
                row["versions"][name]["confirmed"]
                for row in rows
            )
            for name in versions
        }

        print(
            relation,
            "| TOTAL:", len(rows),
            "|", counts,
        )

    print("\nV3 TO V4 TRANSITIONS")

    transitions = Counter()

    for row in valid:

        old = row["versions"]["V3"]["confirmed"]
        new = row["versions"]["V4"]["confirmed"]

        transitions[(old, new)] += 1

    for key, count in sorted(transitions.items()):
        print(key, ":", count)

    recovered = [
        row for row in valid
        if not row["versions"]["V3"]["confirmed"]
        and row["versions"]["V4"]["confirmed"]
    ]

    withheld = [
        row for row in valid
        if row["versions"]["V3"]["confirmed"]
        and not row["versions"]["V4"]["confirmed"]
    ]

    print("\nNEWLY CONFIRMED:", len(recovered))
    print("NEWLY WITHHELD:", len(withheld))

    print("\nNEWLY CONFIRMED REASONS:")

    print(dict(Counter(
        row["versions"]["V4"]["reason"]
        for row in recovered
    )))

    print("\nNEWLY WITHHELD REASONS:")

    print(dict(Counter(
        row["versions"]["V4"]["reason"]
        for row in withheld
    )))

    return recovered, withheld


development = [
    row for row in records
    if row["development_partition"]
]

containment_surface = [
    row for row in development
    if row["requested"] in {"inside", "on"}
]

summarize(
    "200-IMAGE INSIDE/ON REGRESSION",
    containment_surface,
)

summarize(
    "200-IMAGE ALL SELECTED RELATIONS",
    development,
)

recovered, withheld = summarize(
    "1000-IMAGE FULL DATASET",
    records,
)

print("\n===== NEWLY CONFIRMED EXAMPLES =====")

for row in recovered[:20]:

    print(
        row["image_id"],
        "|", row["subject"],
        row["requested"],
        row["target"],
        "| OBSERVED:", row["observed"],
        "| REASON:", row["versions"]["V4"]["reason"],
    )

print("\n===== NEWLY WITHHELD EXAMPLES =====")

for row in withheld[:20]:

    print(
        row["image_id"],
        "|", row["subject"],
        row["requested"],
        row["target"],
        "| REASON:", row["versions"]["V4"]["reason"],
    )

print("\n===== PERFORMANCE =====")

for name, values in timings.items():

    if not values:
        continue

    values = sorted(values)

    p95 = values[int(
        0.95 * (len(values) - 1)
    )]

    print(
        name,
        "| AVG MS:",
        round(sum(values) / len(values), 6),
        "| P95 MS:", round(p95, 6),
        "| MAX MS:", round(max(values), 6),
    )

print("\n===== CORRECTED ROAD TEST =====")

car = {
    "primary_name": "car",
    "synsets": ["car.n.01"],
    "object_id": 1,
    "bbox": {
        "x": 20, "y": 20,
        "width": 30, "height": 30,
    },
}

road = {
    "primary_name": "road",
    "synsets": ["road.n.01"],
    "object_id": 2,
    "bbox": {
        "x": 0, "y": 0,
        "width": 100, "height": 100,
    },
}

result = versions["V4"].verify(
    "inside", "in", car, road
)

road_pass = (
    not result["confirmed"]
    and result["reason"]
    == "target_affordance_not_established"
)

print("CONFIRMED:", result["confirmed"])
print("REASON:", result["reason"])
print("ROAD TEST:", "PASS" if road_pass else "FAIL")

for filename, data in [
    ("all_results.json", records),
    ("newly_confirmed.json", recovered),
    ("newly_withheld.json", withheld),
    ("errors.json", errors),
]:

    with (output_dir / filename).open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            data, file,
            indent=2,
            ensure_ascii=False,
        )

print("\n===== FINAL SUMMARY =====")
print("IMAGES:", len(image_ids))
print("RELATIONSHIPS:", len(records))
print("ERRORS:", len(errors))
print(
    "TOTAL SECONDS:",
    round(time.perf_counter() - start_all, 4),
)

print("SAVED TO:", output_dir)

if errors:
    print("FIRST FIVE ERRORS:", errors[:5])

if not errors and road_pass:
    print("STEP 206B COMPLETE")
else:
    print("STEP 206B REQUIRES REVIEW")
