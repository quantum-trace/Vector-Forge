"""Evidence-based semantic intent suggestions."""

import json
from pathlib import Path
from functools import lru_cache

from scene_query_parser import get_nlp


class SemanticIntent:

    def __init__(self):

        self.nlp = get_nlp()

        path = (
            Path(__file__).resolve().parent
            / "data"
            / "semantic_relationships.json"
        )

        data = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.is_file()
            else {"relationships": {}}
        )

        self.relationships = data["relationships"]

        self.relation_groups = {
            "on": (
                "on",
                "sitting on",
                "standing on",
                "lying on",
                "sleeping on",
                "perched on",
                "walking on",
            ),
            "under": (
                "under",
                "sitting under",
                "standing under",
            ),
            "riding": ("riding",),
            "holding": ("holding",),
            "carrying": ("carrying",),
            "chasing": ("chasing",),
            "wearing": ("wearing",),
            "eating": ("eating",),
            "pulling": ("pulling",),
            "pushing": ("pushing",),
            "above": ("above",),
            "behind": ("behind",),
            "inside": ("inside",),
            "in": ("in",),
        }

    def frequency(self, subject, relation, obj):

        key = f"{subject}|{relation}|{obj}"

        evidence = self.relationships.get(key, {})

        return (
            evidence.get("captions", 0)
            + evidence.get("scene_graphs", 0)
        )

    @lru_cache(maxsize=2048)
    def suggest(self, query):

        if len(query) > 200:
            return []

        if query != query.lower():
            return []

        doc = self.nlp(query)

        tokens = [
            token for token in doc
            if not token.is_space
        ]

        # Only handle simple two-object queries.
        # Preserve complex, negated and modified queries.

        nouns = [
            token for token in tokens
            if token.pos_ == "NOUN"
        ]

        if len(nouns) != 2:
            return []

        first, second = nouns

        prefix = tokens[:first.i]

        middle = tokens[
            first.i + 1:second.i
        ]

        suffix = tokens[second.i + 1:]

        articles = {"a", "an", "the"}

        if any(
            token.lower_ not in articles
            for token in prefix
        ):
            return []

        if suffix:
            return []

        relation_words = [
            token.lower_
            for token in middle
            if token.lower_ not in articles
            and token.lower_ not in {"is", "are"}
        ]

        relation = " ".join(relation_words)

        if relation == "laying on":
            relation = "lying on"

        # Find compatible relationship family.

        family = None

        for base, variants in self.relation_groups.items():

            if relation in variants:

                family = variants
                break

        if family is None:
            return []

        subject = first.lemma_.lower()
        obj = second.lemma_.lower()

        if subject == obj:
            return []

        original_support = sum(
            self.frequency(subject, item, obj)
            for item in family
        )

        reverse_support = sum(
            self.frequency(obj, item, subject)
            for item in family
        )

        # Require strong directional evidence.

        if original_support >= 3:
            return []

        if reverse_support < 5:
            return []

        if reverse_support < 5 * (
            original_support + 1
        ):
            return []

        def noun_phrase(token):

            if token.tag_ == "NNS":
                return token.text

            article = (
                "an"
                if token.text[0] in "aeiou"
                else "a"
            )

            return f"{article} {token.text}"

        ranked = []

        for alternative in family:

            count = self.frequency(
                obj,
                alternative,
                subject,
            )

            if count < 3:
                continue

            suggested_query = (
                f"{noun_phrase(second)} "
                f"{alternative} "
                f"{noun_phrase(first)}"
            )

            ranked.append({
                "query": suggested_query,
                "relation": alternative,
                "frequency": count,
                "original_support": original_support,
                "reverse_support": reverse_support,
                "type": "semantic_intent",
                "automatic": False,
            })

        # Prefer preserving the requested relation,
        # then rank descriptive variants by evidence.

        ranked.sort(
            key=lambda item: (
                item["relation"] != relation,
                -item["frequency"],
                item["query"],
            )
        )

        return ranked[:3]


@lru_cache(maxsize=1)
def get_semantic_intent():

    return SemanticIntent()
