import json
import time

from pathlib import Path
from collections import Counter

from nltk.corpus import wordnet as wn

from scene_graph_engine import SceneGraphEngine
from scene_evidence import evaluate_query_scene

base = Path(
    "calibration_output/directional_benchmark"
)

source = (
    base / "pre_v5" /
    "scene_normalized_results.json"
)

with source.open() as file:
    records = json.load(file)

print("TOTAL QUERIES:", len(records))

started = time.perf_counter()

wn.ensure_loaded()

print(
    "WORDNET LOAD SECONDS:",
    round(time.perf_counter() - started, 4),
)

engine = SceneGraphEngine()

print("LOADED GRAPHS:", len(engine.graphs))

graphs = {}
results = []
timings = []

counts = Counter()
statuses = Counter()
transitions = Counter()

false_positives = []
false_negatives = []

for row in records:

    image_id = int(row["image_id"])

    query = row["effective_query"]

    truth = row["ground_truth"]

    if image_id not in graphs:

        graphs[image_id] = engine.normalize_graph(
            engine.graphs[image_id]
        )

    graph = graphs[image_id]

    started = time.perf_counter()

    result = evaluate_query_scene(
        query,
        graph,
    )

    elapsed = (
        time.perf_counter() - started
    ) * 1000

    timings.append(elapsed)

    predicted = bool(result["confirmed"])

    status = result["status"]

    statuses[status] += 1

    if truth is True:

        outcome = "TP" if predicted else "FN"

    elif truth is False:

        outcome = "FP" if predicted else "TN"

    else:

        outcome = "excluded"

    counts[outcome] += 1

    transitions[
        (row["outcome"], outcome)
    ] += 1

    record = {
        **row,
        "previous_predicted": row["predicted"],
        "previous_outcome": row["outcome"],
        "predicted": predicted,
        "status": status,
        "outcome": outcome,
        "milliseconds": elapsed,
    }

    results.append(record)

    if outcome == "FP":
        false_positives.append(record)

    if outcome == "FN":
        false_negatives.append(record)

tp = counts["TP"]
fp = counts["FP"]
fn = counts["FN"]
tn = counts["TN"]

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

print("\n===== NORMALIZED V5 RESULTS =====")

print("TOTAL QUERIES:", len(results))
print("TP:", tp)
print("FP:", fp)
print("FN:", fn)
print("TN:", tn)
print("EXCLUDED:", counts["excluded"])

print("PRECISION:", round(precision, 6))
print("RECALL:", round(recall, 6))

print("STATUSES:", dict(statuses))

print("\n===== OUTCOME TRANSITIONS =====")

for key, value in sorted(transitions.items()):
    print(key, ":", value)

print("\n===== FALSE POSITIVES =====")

for row in false_positives:

    print(
        row["image_id"],
        "|", row["effective_query"],
        "|", row["status"],
    )

print("\n===== FALSE NEGATIVES =====")

for row in false_negatives:

    print(
        row["image_id"],
        "|", row["effective_query"],
        "|", row["status"],
    )

print("\n===== LATENCY =====")

timings.sort()

print(
    "AVERAGE MS:",
    round(sum(timings) / len(timings), 6),
)

print(
    "MEDIAN MS:",
    round(timings[len(timings) // 2], 6),
)

print(
    "P95 MS:",
    round(
        timings[int(0.95 * (len(timings) - 1))],
        6,
    ),
)

print("MAX MS:", round(max(timings), 6))

print("\n===== FALSE NEGATIVE DISTRIBUTION =====")

print(dict(Counter(
    row["status"]
    for row in false_negatives
)))

destination = (
    base / "scene_normalized_v5_results.json"
)

with destination.open("w") as file:

    json.dump(
        results,
        file,
        indent=2,
        ensure_ascii=False,
    )

print("\nSAVED TO:", destination)

print("STEP 209B.2 COMPLETE")
