"""Build visual-domain language statistics offline."""

import json
import re
import sqlite3

from collections import Counter
from pathlib import Path
from time import perf_counter

from scene_vocabulary import OBJECT_ALIASES, RELATION_ALIASES
from scene_action_vocabulary import ACTION_ALIASES

started = perf_counter()

unigrams = Counter()
bigrams = Counter()
trigrams = Counter()
controlled_words = set()

TOKEN_PATTERN = re.compile(r"[a-z]+")


def tokenize(text):
    return TOKEN_PATTERN.findall(str(text or "").lower())


def add_text(text):

    words = tokenize(text)

    if not words:
        return

    unigrams.update(words)

    bigrams.update(
        " ".join(pair)
        for pair in zip(words, words[1:])
    )

    trigrams.update(
        " ".join(group)
        for group in zip(
            words,
            words[1:],
            words[2:],
        )
    )


db = sqlite3.connect(
    "file:datasets/catalog.sqlite3?mode=ro",
    uri=True,
)

print("Processing COCO captions...", flush=True)

caption_count = 0

for (caption,) in db.execute(
    "SELECT caption FROM captions WHERE language = 'en'"
):

    add_text(caption)
    caption_count += 1

    if caption_count % 100000 == 0:
        print(
            f"Processed {caption_count:,} captions",
            flush=True,
        )

db.close()

print("\nProcessing Visual Genome...", flush=True)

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
            attributes = obj.get("attributes", [])

            if not names:
                continue

            name = names[0]

            objects[obj["object_id"]] = name

            add_text(name)

            for attribute in attributes:

                add_text(attribute)
                add_text(f"{attribute} {name}")

        for relation in graph.get("relationships", []):

            subject = objects.get(
                relation.get("subject_id")
            )

            obj = objects.get(
                relation.get("object_id")
            )

            predicate = relation.get("predicate", "")

            if subject and predicate and obj:
                add_text(
                    f"{subject} {predicate} {obj}"
                )

print("Processing controlled vocabulary...")

for vocabulary in [
    OBJECT_ALIASES,
    RELATION_ALIASES,
    ACTION_ALIASES,
]:

    for canonical, aliases in vocabulary.items():

        for phrase in set(aliases) | {canonical}:

            controlled_words.update(tokenize(phrase))


# Remove extremely rare entries to limit memory usage.
# Controlled vocabulary is preserved separately.

filtered_unigrams = {
    word: count
    for word, count in unigrams.items()
    if count >= 3
}

filtered_bigrams = {
    phrase: count
    for phrase, count in bigrams.items()
    if count >= 3
}

filtered_trigrams = {
    phrase: count
    for phrase, count in trigrams.items()
    if count >= 3
}

vocabulary = {
    "version": 1,
    "caption_count": caption_count,
    "graph_count": graph_count,
    "controlled_words": sorted(controlled_words),
    "unigrams": filtered_unigrams,
}

phrases = {
    "version": 1,
    "bigrams": filtered_bigrams,
    "trigrams": filtered_trigrams,
}

output = Path("data")
output.mkdir(exist_ok=True)

vocabulary_path = output / "visual_query_vocabulary.json"
phrases_path = output / "visual_query_phrases.json"

vocabulary_path.write_text(
    json.dumps(vocabulary, separators=(",", ":")),
    encoding="utf-8",
)

phrases_path.write_text(
    json.dumps(phrases, separators=(",", ":")),
    encoding="utf-8",
)

print("\n--- BUILD REPORT ---")
print("Captions:", caption_count)
print("Scene graphs:", graph_count)
print("Visual words:", len(filtered_unigrams))
print("Visual bigrams:", len(filtered_bigrams))
print("Visual trigrams:", len(filtered_trigrams))
print("Controlled words:", len(controlled_words))

print("\n--- VOCABULARY EVIDENCE ---")

for word in [
    "bouquet", "basket", "flowers",
    "peacock", "barking", "laptop",
    "redcar", "red", "car",
]:

    print(word, "->", unigrams.get(word, 0))

print("\n--- PHRASE EVIDENCE ---")

for phrase in [
    "bouquet of flowers",
    "basket of flowers",
    "pocket of flowers",
    "dog barking",
    "dog baring",
    "girl using laptop",
    "red car",
    "black dog",
    "flower of bouquet",
]:

    counter = (
        bigrams
        if len(phrase.split()) == 2
        else trigrams
    )

    print(phrase, "->", counter.get(phrase, 0))

print("\nVocabulary size:",
      round(vocabulary_path.stat().st_size / 1048576, 3),
      "MB")

print("Phrase dictionary size:",
      round(phrases_path.stat().st_size / 1048576, 3),
      "MB")

print("Build time:",
      round(perf_counter() - started, 3),
      "seconds")

print("\nPASS | Visual-domain vocabulary generated")
print("PASS | Visual phrase statistics generated")
print("PASS | Existing dataset catalog unchanged")
