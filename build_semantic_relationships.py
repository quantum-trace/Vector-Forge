"""Build an offline semantic relationship frequency index."""

import json
import re
import sqlite3

from collections import Counter
from pathlib import Path
from time import perf_counter

started = perf_counter()

caption_relations = Counter()
graph_relations = Counter()

RELATIONS = [
    "sitting on",
    "standing on",
    "lying on",
    "laying on",
    "sleeping on",
    "perched on",
    "walking on",
    "sitting under",
    "standing under",
    "riding",
    "holding",
    "carrying",
    "chasing",
    "wearing",
    "eating",
    "drinking",
    "pulling",
    "pushing",
    "under",
    "above",
    "behind",
    "inside",
    "near",
    "on",
    "in",
]

RELATION_MAP = {
    "laying on": "lying on",
}

relation_pattern = "|".join(
    re.escape(relation)
    for relation in sorted(
        RELATIONS,
        key=len,
        reverse=True,
    )
)

pattern = re.compile(
    r"\b([a-z]+)\s+"
    r"(?:(?:is|are|was|were)\s+)?"
    r"(" + relation_pattern + r")\s+"
    r"(?:(?:a|an|the)\s+)?"
    r"([a-z]+)\b"
)

STOP_WORDS = {
    "a", "an", "the", "is", "are",
    "was", "were", "of", "to",
    "with", "and", "or", "it",
    "this", "that", "his", "her",
    "their", "its", "some", "many",
    "there", "while", "as", "very",
}

def normalize(text):

    return " ".join(
        re.findall(
            r"[a-z]+",
            str(text or "").lower()
        )
    )


def add_relation(counter, subject, relation, obj):

    subject = normalize(subject)
    relation = normalize(relation)
    obj = normalize(obj)

    relation = RELATION_MAP.get(
        relation,
        relation
    )

    if not subject or not relation or not obj:
        return

    if subject in STOP_WORDS or obj in STOP_WORDS:
        return

    if relation not in RELATIONS:
        return

    counter[(subject, relation, obj)] += 1


# --------------------------------------------------
# Extract relationships from captions.
# --------------------------------------------------

db = sqlite3.connect(
    "file:datasets/catalog.sqlite3?mode=ro",
    uri=True,
)

caption_count = 0

print("Extracting caption relationships...", flush=True)

for (caption,) in db.execute(
    "SELECT caption FROM captions WHERE language = 'en'"
):

    text = str(caption or "").lower()

    for match in pattern.finditer(text):

        subject, relation, obj = match.groups()

        add_relation(
            caption_relations,
            subject,
            relation,
            obj,
        )

    caption_count += 1

    if caption_count % 100000 == 0:

        print(
            f"Processed {caption_count:,} captions",
            flush=True,
        )

db.close()


# --------------------------------------------------
# Extract structured Visual Genome relationships.
# --------------------------------------------------

print("\nExtracting scene graph relationships...")

graph_path = Path(
    "datasets/visual_genome/pilot/annotations/"
    "scene_graphs_1000.jsonl"
)

graph_count = 0

with graph_path.open() as file:

    for line in file:

        graph = json.loads(line)
        graph_count += 1

        objects = {}

        for obj in graph.get("objects", []):

            names = obj.get("names", [])

            if names:

                objects[obj["object_id"]] = names[0]

        for relation in graph.get("relationships", []):

            subject = objects.get(
                relation.get("subject_id")
            )

            obj = objects.get(
                relation.get("object_id")
            )

            predicate = relation.get(
                "predicate",
                ""
            )

            if subject and obj and predicate:

                add_relation(
                    graph_relations,
                    subject,
                    predicate,
                    obj,
                )


# --------------------------------------------------
# Save independent relationship evidence.
# --------------------------------------------------

all_keys = (
    set(caption_relations)
    | set(graph_relations)
)

relationships = {}

for key in sorted(all_keys):

    caption_frequency = caption_relations[key]
    graph_frequency = graph_relations[key]

    if caption_frequency + graph_frequency < 3:
        continue

    relationships["|".join(key)] = {
        "captions": caption_frequency,
        "scene_graphs": graph_frequency,
    }

output = Path("data/semantic_relationships.json")

output.parent.mkdir(exist_ok=True)

output.write_text(
    json.dumps(
        {
            "version": 1,
            "caption_count": caption_count,
            "graph_count": graph_count,
            "relationships": relationships,
        },
        separators=(",", ":"),
    ),
    encoding="utf-8",
)

print("\n--- SEMANTIC RELATIONSHIP BUILD REPORT ---")

print("Captions processed:", caption_count)
print("Scene graphs processed:", graph_count)

print(
    "Caption relationship observations:",
    sum(caption_relations.values())
)

print(
    "Scene graph relationship observations:",
    sum(graph_relations.values())
)

print(
    "Unique retained relationships:",
    len(relationships)
)

print(
    "Index size:",
    round(output.stat().st_size / 1048576, 3),
    "MB"
)

print(
    "Build time:",
    round(perf_counter() - started, 3),
    "seconds"
)

print("\nPASS | Semantic relationship index generated")
