"""Conservative grammar and intent suggestions."""

from functools import lru_cache
from scene_query_parser import get_nlp
from visual_query_context import get_visual_query_context


class QueryGrammar:

    def __init__(self):

        self.nlp = get_nlp()
        self.context = get_visual_query_context()

    def plural_forms(self, word):

        forms = {word}

        if word.endswith("y") and len(word) > 1:
            if word[-2] not in "aeiou":
                forms.add(word[:-1] + "ies")
            else:
                forms.add(word + "s")

        elif word.endswith(("s", "x", "ch", "sh", "z")):
            forms.add(word + "es")

        else:
            forms.add(word + "s")

        return sorted(forms)

    @lru_cache(maxsize=2048)
    def suggest(self, query):

        doc = self.nlp(query)

        suggestions = []

        for i in range(len(doc) - 2):

            first, relation, second = doc[i:i+3]

            if relation.lower_ != "of":
                continue

            if first.pos_ != "NOUN":
                continue

            if second.pos_ != "NOUN":
                continue

            if not first.text.islower():
                continue

            if not second.text.islower():
                continue

            original_phrase = (
                f"{first.lower_} of {second.lower_}"
            )

            original_count = (
                self.context.phrase_frequency(
                    original_phrase
                )
            )

            alternatives = set()

            # Test number agreement.
            for form in self.plural_forms(second.lemma_):

                alternatives.add(
                    f"{first.lower_} of {form}"
                )

            # Test alternative noun ordering.
            for form in self.plural_forms(first.lemma_):

                alternatives.add(
                    f"{second.lemma_} of {form}"
                )

            ranked = []

            for phrase in alternatives:

                if phrase == original_phrase:
                    continue

                count = (
                    self.context.phrase_frequency(
                        phrase
                    )
                )

                if count < 10:
                    continue

                if count < 10 * (original_count + 1):
                    continue

                ranked.append((phrase, count))

            ranked.sort(
                key=lambda item: (-item[1], item[0])
            )

            for phrase, count in ranked[:2]:

                start = first.idx
                end = second.idx + len(second.text)

                suggested_query = (
                    query[:start]
                    + phrase
                    + query[end:]
                )

                suggestions.append({
                    "query": suggested_query,
                    "original_phrase": original_phrase,
                    "suggested_phrase": phrase,
                    "original_frequency": original_count,
                    "suggested_frequency": count,
                    "type": "grammar_or_intent",
                    "automatic": False,
                })

        # Add evidence-based semantic intent suggestions.
        from semantic_intent import get_semantic_intent

        semantic_suggestions = (
            get_semantic_intent().suggest(query)
        )

        existing = {
            item["query"] for item in suggestions
        }

        for item in semantic_suggestions:

            if item["query"] not in existing:

                suggestions.append(item)
                existing.add(item["query"])

        return suggestions[:3]


@lru_cache(maxsize=1)
def get_query_grammar():

    return QueryGrammar()
