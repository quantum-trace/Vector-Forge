"""Fresh evaluation of the frozen query engine."""

import random
import json
import statistics
from pathlib import Path
from collections import defaultdict

from intelligent_query_engine import (
    get_intelligent_query_engine
)

rng = random.Random(8157)

clean_queries = [
    "a flamingo standing in shallow water",
    "a raccoon searching for food",
    "a kangaroo jumping across a field",
    "a leopard resting on a branch",
    "a peacock spreading its feathers",
    "a dragonfly sitting on a flower",
    "a hedgehog walking through leaves",
    "a camel walking across the desert",
    "a seagull flying above the beach",
    "a polar bear swimming underwater",
    "a gardener watering plants",
    "a carpenter cutting a wooden plank",
    "a doctor examining a patient",
    "a painter standing beside an easel",
    "a dancer performing on a stage",
    "a child blowing soap bubbles",
    "a man repairing a bicycle",
    "a woman reading a newspaper",
    "a photographer holding a camera",
    "a swimmer diving into a pool",
    "a purple backpack on a bench",
    "a broken mirror on the floor",
    "a green suitcase beside a door",
    "a candle burning inside a lantern",
    "a silver necklace on a cushion",
    "a bowl of blueberries",
    "a plate of pancakes",
    "a jar of honey",
    "a basket of peaches",
    "a slice of watermelon",
    "a rainbow above a village",
    "a volcano surrounded by clouds",
    "a frozen lake beneath mountains",
    "a waterfall flowing between rocks",
    "a wooden cabin in a forest",
    "a passenger airplane above clouds",
    "a submarine beneath the ocean",
    "a yellow taxi near a station",
    "a tractor pulling a trailer",
    "a sailboat approaching a harbor",
]

protected_queries = [
    "mumbai",
    "rishikesh",
    "varanasi",
    "jaipur",
    "ladakh",
    "nainital",
    "kanyakumari",
    "amritsar",
    "cherrapunji",
    "vrindavan",
    "pytorch",
    "leetcode",
    "codeforces",
    "scikit-learn",
    "opencv",
    "chromebook",
    "playstation",
    "snapdragon",
    "spacex",
    "OnePlus",
    "a dog riding a horse",
    "a lion wearing a crown",
    "a refrigerator on a bicycle",
    "a whale flying above a city",
    "a chair hanging from a tree",
    "a rabbit chasing a tiger",
    "a fish sitting on a chair",
    "a giraffe inside a car",
    "a monkey holding an elephant",
    "a house floating in the sky",
]

def corrupt(query, kind):

    words = query.split()

    positions = [
        i for i, word in enumerate(words)
        if len(word) >= 5
    ]

    index = rng.choice(positions)
    word = words[index]

    pos = rng.randrange(1, len(word) - 1)

    if kind == "deletion":

        changed = word[:pos] + word[pos+1:]

    elif kind == "insertion":

        letter = rng.choice(
            "abcdefghijklmnopqrstuvwxyz"
        )

        changed = (
            word[:pos] + letter + word[pos:]
        )

    elif kind == "substitution":

        letter = rng.choice([
            char for char in
            "abcdefghijklmnopqrstuvwxyz"
            if char != word[pos]
        ])

        changed = (
            word[:pos] + letter + word[pos+1:]
        )

    else:

        changed = word

    words[index] = changed

    return " ".join(words)


tests = []

for query in clean_queries:

    tests.append(("clean", query, query))

    tests.append((
        "missing_spaces",
        query.replace(" ", ""),
        query
    ))

    for kind in [
        "deletion",
        "insertion",
        "substitution",
    ]:

        tests.append((
            kind,
            corrupt(query, kind),
            query
        ))

for query in protected_queries:

    tests.append(("protected", query, query))

rng.shuffle(tests)

engine = get_intelligent_query_engine()

stats = defaultdict(lambda: defaultdict(int))

records = []
times = []

for category, query, expected in tests:

    result = engine.process(query)

    actual = result["effective_query"]

    suggestions = [
        item["query"]
        for item in result["suggestions"]
    ]

    exact = actual == expected

    recoverable = (
        exact or expected in suggestions
    )

    automatic = result["status"] == "corrected"

    row = stats[category]

    row["total"] += 1
    row["exact"] += int(exact)
    row["recoverable"] += int(recoverable)
    row["automatic"] += int(automatic)

    row["correct_auto"] += int(
        automatic and exact
    )

    row["wrong_auto"] += int(
        automatic and not exact
    )

    row["false_change"] += int(
        query == expected and actual != query
    )

    row["unwanted_suggestion"] += int(
        query == expected and bool(suggestions)
    )

    times.append(result["processing_ms"])

    records.append({
        "category": category,
        "input": query,
        "expected": expected,
        "actual": actual,
        "status": result["status"],
        "suggestions": suggestions,
        "exact": exact,
        "recoverable": recoverable,
        "processing_ms": result["processing_ms"],
    })

print("\n--- HELD-OUT CATEGORY REPORT ---")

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

auto = sum(row["automatic"] for row in stats.values())

correct = sum(
    row["correct_auto"] for row in stats.values()
)

wrong = sum(
    row["wrong_auto"] for row in stats.values()
)

print("\n--- OVERALL HELD-OUT REPORT ---")
print("Total queries:", len(tests))
print("Automatic corrections:", auto)
print("Correct automatic:", correct)
print("Wrong automatic:", wrong)

if auto:
    print(
        "Automatic precision:",
        round(100 * correct / auto, 2),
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

print("\n--- UNSAFE AUTOMATIC CORRECTIONS ---")

for record in records:

    if (
        record["status"] == "corrected"
        and not record["exact"]
    ):

        print("\nINPUT:", record["input"])
        print("EXPECTED:", record["expected"])
        print("ACTUAL:", record["actual"])

print("\n--- PROTECTED QUERY FAILURES ---")

for record in records:

    if record["category"] not in {
        "clean", "protected"
    }:
        continue

    if not record["exact"] or record["suggestions"]:

        print("\nINPUT:", record["input"])
        print("ACTUAL:", record["actual"])
        print("SUGGESTIONS:", record["suggestions"])

output = Path("benchmark_query_heldout_results.json")

output.write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\nReport saved:", output)
