import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

BASE = Path("benchmarks/clip_512")
INPUT = BASE / "results_multiseed.csv"
CONFIG_OUTPUT = BASE / "summary_by_config.csv"
BUILD_OUTPUT = BASE / "summary_build_metrics.csv"

T_CRITICAL_DF4 = 2.776
EXPECTED_SEEDS = {42, 123, 456, 789, 2026}

with INPUT.open(newline="") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 225:
    raise SystemExit(f"Expected 225 rows, found {len(rows)}")

seeds = {int(r["build_seed"]) for r in rows}
if seeds != EXPECTED_SEEDS:
    raise SystemExit(f"Unexpected build seeds: {sorted(seeds)}")

metrics = [
    "recall", "p50_ms", "p95_ms", "p99_ms",
    "speedup_p50", "avg_distance_computations"
]

def summarize(values):
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    margin = T_CRITICAL_DF4 * sd / math.sqrt(n) if n > 1 else 0.0

    return {
        "mean": mean,
        "stddev": sd,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "min": min(values),
        "max": max(values),
        "n": n,
    }

# One observation per independent build seed and configuration.
groups = defaultdict(list)
for row in rows:
    key = (
        int(row["M"]),
        int(row["ef_search"]),
        int(row["k"]),
    )
    groups[key].append(row)

config_fields = ["M", "ef_search", "k"]
for metric in metrics:
    config_fields += [
        f"{metric}_mean",
        f"{metric}_stddev",
        f"{metric}_ci95_low",
        f"{metric}_ci95_high",
        f"{metric}_min",
        f"{metric}_max",
    ]
config_fields.append("seed_count")

with CONFIG_OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=config_fields)
    writer.writeheader()

    for (M, ef, k), group in sorted(groups.items()):
        if len(group) != 5:
            raise SystemExit(
                f"Expected five seeds for M={M}, ef={ef}, k={k}; "
                f"found {len(group)}"
            )

        result = {"M": M, "ef_search": ef, "k": k}

        for metric in metrics:
            values = [float(r[metric]) for r in group]
            stats = summarize(values)

            for name in (
                "mean", "stddev", "ci95_low", "ci95_high", "min", "max"
            ):
                result[f"{metric}_{name}"] = stats[name]

        result["seed_count"] = len(group)
        writer.writerow(result)

# Build metrics are repeated across 15 search configurations per seed.
# Deduplicate to one build observation per M and seed.
builds = {}
for row in rows:
    key = (int(row["M"]), int(row["build_seed"]))
    value = (
        float(row["build_ms"]),
        int(row["vector_bytes"]),
        int(row["graph_bytes"]),
        int(row["index_bytes"]),
    )

    if key in builds and builds[key] != value:
        raise SystemExit(f"Inconsistent build metrics for {key}")

    builds[key] = value

build_fields = [
    "M", "build_time_mean_ms", "build_time_stddev_ms",
    "build_time_ci95_low_ms", "build_time_ci95_high_ms",
    "build_time_min_ms", "build_time_max_ms",
    "vector_bytes_mean", "graph_bytes_mean", "index_bytes_mean",
    "seed_count",
]

with BUILD_OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=build_fields)
    writer.writeheader()

    for M in sorted({key[0] for key in builds}):
        observations = [
            builds[(M, seed)]
            for seed in sorted(EXPECTED_SEEDS)
            if (M, seed) in builds
        ]

        if len(observations) != 5:
            raise SystemExit(f"Expected five builds for M={M}")

        stats = summarize([x[0] for x in observations])

        writer.writerow({
            "M": M,
            "build_time_mean_ms": stats["mean"],
            "build_time_stddev_ms": stats["stddev"],
            "build_time_ci95_low_ms": stats["ci95_low"],
            "build_time_ci95_high_ms": stats["ci95_high"],
            "build_time_min_ms": stats["min"],
            "build_time_max_ms": stats["max"],
            "vector_bytes_mean": statistics.mean(x[1] for x in observations),
            "graph_bytes_mean": statistics.mean(x[2] for x in observations),
            "index_bytes_mean": statistics.mean(x[3] for x in observations),
            "seed_count": len(observations),
        })

print("Analysis completed.")
print("Configurations analyzed:", len(groups))
print("Independent graph builds:", len(builds))
print("Configuration summary:", CONFIG_OUTPUT)
print("Build summary:", BUILD_OUTPUT)
