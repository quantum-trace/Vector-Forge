import json
import time

from pathlib import Path
from collections import Counter, defaultdict

from scene_graph_engine import SceneGraphEngine
from scene_evidence import evaluate_query_scene

ROOT = Path(
    "calibration_output/directional_benchmark"
)

data = json.loads(
    (ROOT / "benchmark_validated.json").read_text()
)

started = time.perf_counter()

engine = SceneGraphEngine()

print("LOADED GRAPHS:", len(engine.graphs))

print(
    "GRAPH LOAD SECONDS:",
    round(time.perf_counter() - started, 3)
)

# Warm up the query parser.
evaluate_query_scene("a cat on a sofa", None)

metrics = Counter()
statuses = Counter()
categories = defaultdict(Counter)

times = []
results = []

reverse_total = 0
reverse_rejected = 0
missing_graphs = 0

for item in data["images"]:

    raw_graph = engine.get_graph(item["image_id"])

    if raw_graph is None:
        missing_graphs += 1

    graph = engine.normalize_graph(raw_graph)

    for query in item["queries"]:

        started = time.perf_counter()

        result = evaluate_query_scene(
            query["query"],
            graph
        )

        elapsed = (
            time.perf_counter() - started
        ) * 1000

        times.append(elapsed)

        truth = query["ground_truth"]
        predicted = result["confirmed"]
        status = result["status"]

        statuses[status] += 1

        category = item["predicate"]

        if truth is True:

            outcome = "TP" if predicted else "FN"

        elif truth is False:

            outcome = "FP" if predicted else "TN"

        else:

            outcome = "excluded"

        metrics[outcome] += 1
        categories[category][outcome] += 1

        candidate_type = query.get(
            "candidate_type", ""
        )

        if (
            "reverse" in candidate_type.lower()
            and truth is False
        ):
            reverse_total += 1

            if not predicted:
                reverse_rejected += 1

        results.append({
            "image_id": item["image_id"],
            "query": query["query"],
            "predicate": category,
            "candidate_type": candidate_type,
            "ground_truth": truth,
            "predicted": predicted,
            "status": status,
            "outcome": outcome,
            "milliseconds": elapsed,
        })

tp = metrics["TP"]
fp = metrics["FP"]
fn = metrics["FN"]
tn = metrics["TN"]

print("\n===== OVERALL RESULTS =====")

print("TOTAL QUERIES:", len(results))
print("MISSING GRAPHS:", missing_graphs)

print("TP:", tp)
print("FP:", fp)
print("FN:", fn)
print("TN:", tn)

print("EXCLUDED:", metrics["excluded"])

print(
    "PRECISION:",
    round(tp / (tp + fp), 4)
    if tp + fp else "undefined"
)

print(
    "RECALL:",
    round(tp / (tp + fn), 4)
    if tp + fn else "undefined"
)

print(
    "REVERSE REJECTION:",
    f"{reverse_rejected}/{reverse_total}"
)

print("STATUSES:", dict(statuses))

print("\n===== LATENCY =====")

print(
    "AVERAGE MS:",
    round(sum(times) / len(times), 3)
)

print("MAXIMUM MS:", round(max(times), 3))

print("\n===== RELATIONSHIP CATEGORIES =====")

for category, counts in sorted(categories.items()):

    print(category, "|", dict(counts))

print("\n===== FALSE POSITIVES =====")

for row in results:

    if row["outcome"] == "FP":

        print(
            row["image_id"],
            "|", row["query"],
            "|", row["status"]
        )

print("\n===== FALSE NEGATIVES =====")

for row in results:

    if row["outcome"] == "FN":

        print(
            row["image_id"],
            "|", row["query"],
            "|", row["status"]
        )

output = ROOT / "scene_directional_results.json"

output.write_text(
    json.dumps(results, indent=2)
)

print("\nSAVED TO:", output)

print("SCENE DIRECTIONAL BENCHMARK COMPLETE")
