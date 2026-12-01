#!/usr/bin/env python3

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path("calibration_output/benchmark_v2")
SCORES = ROOT / "scores/blip_itm_scores.json"
OUT = ROOT / "evaluation"
K = 60

GAIN = {"R": 2, "P": 1, "I": 0}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate():
    data = load(SCORES)
    queries = load(ROOT / "queries.json")

    if data["successful_pairs"] != 400 or data["failed_pairs"] != 0:
        raise ValueError("BLIP benchmark incomplete")

    grouped = defaultdict(list)

    for x in data["results"]:
        grouped[x["query_id"]].append(x)

    if len(queries) != 20 or len(data["results"]) != 400:
        raise ValueError("Expected 20 queries and 400 results")

    for q in queries:
        qid = q["id"]
        folder = ROOT / "candidates" / f"query_{qid:02d}"

        candidates = load(folder / "candidates.json")
        labels = load(folder / "reviewed_labels.json")
        items = grouped[qid]

        if len(items) != 20:
            raise ValueError(f"Q{qid}: missing BLIP results")

        cmap = {x["rank"]: x for x in candidates}
        lmap = {x["rank"]: x["label"] for x in labels}

        if len(cmap) != 20 or len(lmap) != 20:
            raise ValueError(f"Q{qid}: duplicate ranks")

        if sorted(x["clip_rank"] for x in items) != list(range(1, 21)):
            raise ValueError(f"Q{qid}: invalid CLIP ranks")

        if sorted(x["blip_rank"] for x in items) != list(range(1, 21)):
            raise ValueError(f"Q{qid}: invalid BLIP ranks")

        for x in items:
            rank = x["clip_rank"]

            if x["title"] != cmap[rank]["title"]:
                raise ValueError(f"Q{qid}: candidate mismatch")

            if x["label"] != lmap[rank]:
                raise ValueError(f"Q{qid}: label mismatch")

            if x["query"] != q["query"]:
                raise ValueError(f"Q{qid}: query mismatch")

            if x["category"] != q["category"]:
                raise ValueError(f"Q{qid}: category mismatch")

            if not 0 <= x["blip_match_probability"] <= 1:
                raise ValueError("Invalid BLIP score")

        expected = sorted(
            items,
            key=lambda x: (-x["blip_match_probability"], x["clip_rank"])
        )

        for rank, x in enumerate(expected, 1):
            if x["blip_rank"] != rank:
                raise ValueError(f"Q{qid}: incorrect BLIP ranking")

    if data["dataset_sha256"] != dataset_hash():
        raise ValueError("Dataset fingerprint mismatch")

    return queries, grouped


def dataset_hash():
    import hashlib

    digest = hashlib.sha256()
    digest.update((ROOT / "queries.json").read_bytes())

    for qid in range(1, 21):
        folder = ROOT / "candidates" / f"query_{qid:02d}"

        for name in ("candidates.json", "reviewed_labels.json"):
            digest.update((folder / name).read_bytes())

    return digest.hexdigest()


def dcg(items, k):
    return sum(
        GAIN[x["label"]] / math.log2(position + 1)
        for position, x in enumerate(items[:k], 1)
    )


def metrics(ranked, all_items):
    ideal = sorted(
        all_items,
        key=lambda x: GAIN[x["label"]],
        reverse=True,
    )

    result = {}

    for k in (5, 10):
        top = ranked[:k]

        result[f"P@{k}"] = sum(
            x["label"] == "R" for x in top
        ) / k

        result[f"relaxed_P@{k}"] = sum(
            x["label"] in {"R", "P"} for x in top
        ) / k

        ideal_dcg = dcg(ideal, k)
        result[f"NDCG@{k}"] = (
            dcg(ranked, k) / ideal_dcg if ideal_dcg else 0.0
        )

    result["MRR"] = next(
        (
            1 / position
            for position, x in enumerate(ranked, 1)
            if x["label"] == "R"
        ),
        0.0,
    )

    return result


def average(rows):
    names = rows[0].keys()

    return {
        name: sum(x[name] for x in rows) / len(rows)
        for name in names
    }


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {OUT}")

    queries, grouped = validate()

    print("Input validation passed.")
    print("Building CLIP, BLIP and RRF rankings...")

    per_query = []
    all_metrics = defaultdict(list)
    category_metrics = defaultdict(lambda: defaultdict(list))
    disagreements = []

    for q in queries:
        qid = q["id"]
        items = grouped[qid]

        clip = sorted(items, key=lambda x: x["clip_rank"])
        blip = sorted(items, key=lambda x: x["blip_rank"])

        rrf = sorted(
            items,
            key=lambda x: (
                -(
                    1 / (K + x["clip_rank"])
                    + 1 / (K + x["blip_rank"])
                ),
                x["clip_rank"],
                x["blip_rank"],
            ),
        )

        rankings = {"CLIP": clip, "BLIP": blip, "RRF": rrf}

        row = {
            "query_id": qid,
            "query": q["query"],
            "category": q["category"],
            "metrics": {},
        }

        for method, ranking in rankings.items():
            result = metrics(ranking, items)
            row["metrics"][method] = result
            all_metrics[method].append(result)
            category_metrics[q["category"]][method].append(result)

        clip_top = {x["title"] for x in clip[:5]}
        blip_top = {x["title"] for x in blip[:5]}

        disagreements.append({
            "query_id": qid,
            "clip_only_top5": [
                x["title"] for x in clip[:5]
                if x["title"] not in blip_top
            ],
            "blip_only_top5": [
                x["title"] for x in blip[:5]
                if x["title"] not in clip_top
            ],
            "rrf_top5": [
                {
                    "title": x["title"],
                    "label": x["label"],
                    "clip_rank": x["clip_rank"],
                    "blip_rank": x["blip_rank"],
                }
                for x in rrf[:5]
            ],
        })

        per_query.append(row)

    summary = {
        method: average(rows)
        for method, rows in all_metrics.items()
    }

    categories = {
        category: {
            method: average(rows)
            for method, rows in methods.items()
        }
        for category, methods in category_metrics.items()
    }

    OUT.mkdir(parents=True, exist_ok=True)

    def write(name, obj):
        (OUT / name).write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    write("metrics_summary.json", {
        "queries": 20,
        "candidate_pairs": 400,
        "rrf_k": K,
        "gain": GAIN,
        "macro_average": summary,
    })

    write("per_query_metrics.json", per_query)
    write("category_metrics.json", categories)
    write("ranking_disagreements.json", disagreements)

    report = [
        "# VectorForge Benchmark V2 Evaluation",
        "",
        "Macro-average across 20 queries.",
        "",
        "R=2, P=1, I=0 for NDCG.",
        "Strict precision and MRR count R only.",
        "Relaxed precision counts R and P.",
        "",
        "| Method | P@5 | P@10 | NDCG@5 | NDCG@10 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for method, m in summary.items():
        report.append(
            f"| {method} | {m['P@5']:.4f} | {m['P@10']:.4f} "
            f"| {m['NDCG@5']:.4f} | {m['NDCG@10']:.4f} "
            f"| {m['MRR']:.4f} |"
        )

    report += [
        "",
        "## Category-wise NDCG@10",
        "",
        "| Category | CLIP | BLIP | RRF |",
        "|---|---:|---:|---:|",
    ]

    for category, methods in categories.items():
        report.append(
            f"| {category} | {methods['CLIP']['NDCG@10']:.4f} "
            f"| {methods['BLIP']['NDCG@10']:.4f} "
            f"| {methods['RRF']['NDCG@10']:.4f} |"
        )

    (OUT / "evaluation_report.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\n========== BENCHMARK V2 RESULTS ==========")
    print(f"{'Method':<10} {'P@5':>8} {'P@10':>8} "
          f"{'NDCG@5':>9} {'NDCG@10':>9} {'MRR':>8}")

    for method, m in summary.items():
        print(
            f"{method:<10} {m['P@5']:>8.4f} "
            f"{m['P@10']:>8.4f} {m['NDCG@5']:>9.4f} "
            f"{m['NDCG@10']:>9.4f} {m['MRR']:>8.4f}"
        )

    print("\nSaved evaluation artifacts to:", OUT)


if __name__ == "__main__":
    main()
