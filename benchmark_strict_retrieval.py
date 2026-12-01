import json
import time

from pathlib import Path
from collections import Counter

from nltk.corpus import wordnet as wn

from scene_graph_engine import SceneGraphEngine
from scene_query_profile import profile_query

from hybrid_candidate_scoring import (
    score_hybrid_candidate,
)

BASE = Path(
    "calibration_output/directional_benchmark"
)

source = BASE / "scene_normalized_v5_results.json"

with source.open() as f:
    rows = json.load(f)

wn.ensure_loaded()

engine = SceneGraphEngine()

graphs = {}

results = []

counts = Counter()
reasons = Counter()

timings = []

print("BENCHMARK QUERIES:", len(rows))

for row in rows:

    image_id = int(row["image_id"])

    if image_id not in graphs:

        raw = engine.get_graph(image_id)

        graphs[image_id] = (
            engine.normalize_graph(raw)
            if raw is not None
            else None
        )

    graph = graphs[image_id]

    query = row["effective_query"]

    started = time.perf_counter()

    profile = profile_query(query)

    result = score_hybrid_candidate(
        candidate={
            "id": image_id,
            "clip_similarity": 0.40,
            "blip_score": 0.99,
        },
        query_profile=profile,
        graph=graph,
    )

    elapsed = (
        time.perf_counter() - started
    ) * 1000

    timings.append(elapsed)

    predicted = result["accepted"]

    truth = row["ground_truth"]

    if truth is True:
        outcome = "TP" if predicted else "FN"

    elif truth is False:
        outcome = "FP" if predicted else "TN"

    else:
        outcome = "excluded"

    counts[outcome] += 1

    eligibility = result[
        "relationship_eligibility"
    ]

    reasons[eligibility["reason"]] += 1

    results.append({
        "image_id": image_id,
        "query": query,
        "ground_truth": truth,
        "accepted": predicted,
        "outcome": outcome,
        "scene_status": result["scene_status"],
        "eligibility": eligibility,
        "milliseconds": elapsed,
    })

    if outcome == "FP":

        print(
            "FALSE POSITIVE:",
            image_id,
            "|", query,
            "|", eligibility["reason"],
        )

    if image_id == 2387686:

        print(
            "SKIING CASE:",
            query,
            "| ACCEPTED:", predicted,
            "|", eligibility["reason"],
        )

tp = counts["TP"]
fp = counts["FP"]
fn = counts["FN"]
tn = counts["TN"]

precision = tp / (tp + fp) if tp + fp else 0

recall = tp / (tp + fn) if tp + fn else 0

destination = BASE / "strict_retrieval_results.json"

with destination.open("w") as f:

    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("\n===== FINAL SUMMARY =====")

for name in ["TP", "FP", "FN", "TN", "excluded"]:

    print(name + ":", counts[name])

print("PRECISION:", round(precision, 6))
print("RECALL:", round(recall, 6))

print("\n===== ELIGIBILITY REASONS =====")

for reason, count in reasons.most_common():

    print(reason, ":", count)

print("\n===== LATENCY =====")

print(
    "AVERAGE MS:",
    round(sum(timings) / len(timings), 6),
)

print("MAX MS:", round(max(timings), 6))

print("SAVED TO:", destination)

print("STEP 212B COMPLETE")
