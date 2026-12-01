"""Reproducible query understanding evaluation."""

import random
import json
import statistics
from pathlib import Path
from collections import defaultdict
from intelligent_query_engine import (
    get_intelligent_query_engine
)

rng = random.Random(147)

clean_queries = [
    "a penguin standing on ice",
    "a yellow umbrella in the rain",
    "a rabbit eating a carrot",
    "a helicopter flying over mountains",
    "a zebra standing near a tree",
    "a squirrel climbing a fence",
    "a motorcycle parked beside a building",
    "a firefighter holding a hose",
    "a butterfly resting on a leaf",
    "a dolphin jumping out of water",
    "a tiger walking through grass",
    "a giraffe eating leaves",
    "a sheep standing in a field",
    "a train crossing a bridge",
    "a boat floating on a lake",
    "a chef cutting vegetables",
    "a musician playing a guitar",
    "a baby holding a toy",
    "a person wearing sunglasses",
    "a monkey sitting in a tree",
    "a horse jumping over a fence",
    "a bear walking through snow",
    "a skateboard on the pavement",
    "a bicycle leaning against a wall",
    "a truck carrying wooden logs",
    "a plate of strawberries",
    "a basket of oranges",
    "a bowl of cherries",
    "a glass of lemonade",
    "a field of sunflowers",
    "a forest covered in snow",
    "a waterfall surrounded by trees",
    "a castle beside a river",
    "a lighthouse near the ocean",
    "a mountain reflected in water",
    "a colorful kite in the sky",
    "a camera resting on a desk",
    "a clock hanging on a wall",
    "a sandwich on a wooden plate",
    "a crocodile swimming in a river",
    "a turtle walking on sand",
    "a fox hiding behind a bush",
    "a wolf standing on a rock",
    "a parrot sitting on a branch",
    "a person opening a window",
    "a woman painting a picture",
    "a boy throwing a football",
    "a girl holding a teddy bear",
    "a farmer driving a tractor",
    "a police officer riding a bicycle",
]

protected_queries = [
    "NVIDIA",
    "GitHub",
    "OpenAI",
    "Photoshop",
    "JavaScript",
    "Kubernetes",
    "PostgreSQL",
    "HuggingFace",
    "meerut",
    "uttarakhand",
    "bengaluru",
    "hyderabad",
    "chandigarh",
    "himachal",
    "tajmahal",
    "chandrayaan",
    "sundarbans",
    "darjeeling",
    "macbook",
    "thinkpad",
    "whatsapp",
    "instagram",
    "minecraft",
    "raspberrypi",
    "a bird carrying an elephant",
    "a bicycle on a roof",
    "a table standing on a chair",
    "a mouse chasing a lion",
    "a fish wearing sunglasses",
    "a person inside a refrigerator",
    "a bus on top of a car",
    "a cat riding a bicycle",
    "a tree growing inside a house",
    "an elephant sitting on a sofa",
    "a dog holding an umbrella",
]

def corrupt(query, kind):

    words = query.split()

    eligible = [
        i for i, word in enumerate(words)
        if len(word) >= 5
    ]

    if not eligible:
        return query

    index = rng.choice(eligible)
    word = words[index]

    position = rng.randrange(1, len(word) - 1)

    if kind == "missing_character":

        changed = (
            word[:position]
            + word[position + 1:]
        )

    elif kind == "extra_character":

        changed = (
            word[:position]
            + word[position]
            + word[position:]
        )

    elif kind == "swapped_characters":

        positions = [
            i for i in range(len(word) - 1)
            if word[i] != word[i + 1]
        ]

        if not positions:
            return query

        position = rng.choice(positions)

        changed = (
            word[:position]
            + word[position + 1]
            + word[position]
            + word[position + 2:]
        )

    else:
        return query

    words[index] = changed

    return " ".join(words)


tests = []

for query in clean_queries:

    tests.append(("clean", query, query))

    tests.append((
        "missing_spaces",
        query.replace(" ", ""),
        query,
    ))

    for kind in [
        "missing_character",
        "extra_character",
        "swapped_characters",
    ]:

        corrupted = corrupt(query, kind)

        if corrupted != query:
            tests.append((kind, corrupted, query))

    combined = corrupt(
        query, "missing_character"
    ).replace(" ", "")

    tests.append((
        "combined_errors",
        combined,
        query,
    ))

for query in protected_queries:

    tests.append((
        "protected",
        query,
        query,
    ))

# Avoid duplicate benchmark inputs.
tests = list(dict.fromkeys(tests))

rng.shuffle(tests)

engine = get_intelligent_query_engine()

stats = defaultdict(lambda: defaultdict(int))
records = []
times = []

for category, query, expected in tests:

    result = engine.process(query)

    effective = result["effective_query"]

    suggestions = [
        item["query"]
        for item in result["suggestions"]
    ]

    status = result["status"]

    correct = effective == expected

    recoverable = (
        correct or expected in suggestions
    )

    row = stats[category]

    row["total"] += 1
    row["exact"] += int(correct)
    row["recoverable"] += int(recoverable)

    if status == "corrected":

        row["automatic"] += 1
        row["correct_auto"] += int(correct)
        row["wrong_auto"] += int(not correct)

    if status == "suggestion":
        row["suggested"] += 1

    if query == expected:

        row["false_change"] += int(
            effective != query
        )

        row["unwanted_suggestion"] += int(
            bool(suggestions)
        )

    times.append(result["processing_ms"])

    records.append({
        "category": category,
        "input": query,
        "expected": expected,
        "effective": effective,
        "status": status,
        "suggestions": suggestions,
        "exact": correct,
        "recoverable": recoverable,
        "processing_ms": result["processing_ms"],
    })

print("\n--- CATEGORY REPORT ---")

for category, row in sorted(stats.items()):

    print("\nCATEGORY:", category)

    for key, value in row.items():
        print(f"  {key}: {value}")

    print(
        "  Exact accuracy:",
        round(100 * row["exact"] / row["total"], 2),
        "%"
    )

    print(
        "  Recoverable accuracy:",
        round(
            100 * row["recoverable"] / row["total"],
            2
        ),
        "%"
    )

total_auto = sum(
    row["automatic"] for row in stats.values()
)

correct_auto = sum(
    row["correct_auto"] for row in stats.values()
)

wrong_auto = sum(
    row["wrong_auto"] for row in stats.values()
)

print("\n--- OVERALL REPORT ---")
print("Total queries:", len(tests))
print("Automatic corrections:", total_auto)
print("Correct automatic:", correct_auto)
print("Wrong automatic:", wrong_auto)

if total_auto:

    print(
        "Automatic precision:",
        round(100 * correct_auto / total_auto, 2),
        "%"
    )

print(
    "False changes:",
    sum(row["false_change"] for row in stats.values())
)

print(
    "Unwanted suggestions:",
    sum(
        row["unwanted_suggestion"]
        for row in stats.values()
    )
)

print("\n--- LATENCY ---")
print("Average:", round(statistics.mean(times), 3), "ms")
print("Median:", round(statistics.median(times), 3), "ms")
print(
    "P95:",
    round(statistics.quantiles(times, n=100)[94], 3),
    "ms"
)
print("Maximum:", round(max(times), 3), "ms")

print("\n--- INCORRECT AUTOMATIC CORRECTIONS ---")

failures = [
    record for record in records
    if record["status"] == "corrected"
    and not record["exact"]
]

for record in failures[:30]:

    print("\nINPUT:", record["input"])
    print("EXPECTED:", record["expected"])
    print("ACTUAL:", record["effective"])

print("\n--- PROTECTED QUERY FAILURES ---")

for record in records:

    if record["category"] not in {
        "clean", "protected"
    }:
        continue

    if not record["exact"] or record["suggestions"]:

        print("\nINPUT:", record["input"])
        print("ACTUAL:", record["effective"])
        print("SUGGESTIONS:", record["suggestions"])

output = Path(
    "benchmark_query_understanding_results.json"
)

output.write_text(
    json.dumps(records, indent=2),
    encoding="utf-8",
)

print("\nFull report saved:", output)
