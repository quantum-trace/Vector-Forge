"""Lightweight offline query understanding for VectorForge."""

import re
import math
from functools import lru_cache
from importlib.resources import files
from time import perf_counter

import wordsegment
from visual_query_context import get_visual_query_context
from symspellpy import SymSpell, Verbosity


class QueryUnderstanding:

    def __init__(self):

        self.sym = SymSpell(
            max_dictionary_edit_distance=2,
            prefix_length=7,
        )

        dictionary = files("symspellpy").joinpath(
            "frequency_dictionary_en_82_765.txt"
        )

        if not self.sym.load_dictionary(
            str(dictionary),
            term_index=0,
            count_index=1,
        ):
            raise RuntimeError("Dictionary loading failed.")

        wordsegment.load()
        self.context = get_visual_query_context()

    def known(self, word):

        return (
            word in self.sym.words
            or self.context.word_frequency(word) >= 100
            or word in self.context.controlled_words
        )

    @lru_cache(maxsize=4096)
    def split_word(self, word):

        if self.known(word) or len(word) < 6:
            return (word,)

        # Prefer plausible whole-word spelling corrections
        # over speculative word boundaries.
        candidates = self.sym.lookup(
            word,
            Verbosity.CLOSEST,
            max_edit_distance=2,
        )

        plausible_spelling = any(
            item.distance == 1
            and (
                self.context.word_frequency(item.term) >= 3
                or item.term in self.context.controlled_words
            )
            for item in candidates
        )

        if plausible_spelling:
            return (word,)

        # Only accept visually supported segmentation.
        from visual_query_segmentation import (
            VisualQuerySegmenter
        )

        if not hasattr(self, "_visual_segmenter"):
            self._visual_segmenter = VisualQuerySegmenter(
                self.sym
            )

        result = self._visual_segmenter.evaluate(word)

        if result["status"] == "corrected":
            return tuple(result["corrected"].split())

        return (word,)

    @lru_cache(maxsize=4096)
    def spelling_candidates(self, word):

        if self.known(word) or len(word) < 4:
            return ()

        suggestions = self.sym.lookup(
            word,
            Verbosity.CLOSEST,
            max_edit_distance=2,
        )

        return tuple(
            (item.term, item.distance, item.count)
            for item in suggestions[:20]
        )

    def correct_word(self, word):

        candidates = self.spelling_candidates(word)

        if not candidates:
            return word, "unchanged", []

        best = candidates[0]
        alternatives = [item[0] for item in candidates[:10]]

        # Unique closest dictionary match.
        if len(candidates) == 1 and len(word) >= 5:
            return best[0], "corrected", alternatives

        # Conservative correction for one-edit mistakes.
        if best[1] == 1 and len(candidates) > 1:

            ratio = best[2] / max(candidates[1][2], 1)

            if ratio >= 4:
                return best[0], "corrected", alternatives

        # Handle excessive repeated characters.
        reduced = re.sub(r"(.)\1{2,}", r"\1", word)

        if reduced != word and self.known(reduced):
            return reduced, "corrected", alternatives

        # Do not force ambiguous spelling changes.
        return word, "ambiguous", alternatives

    @lru_cache(maxsize=2048)
    def process(self, query):

        started = perf_counter()

        original = str(query)
        normalized = " ".join(original.split())

        changes = []
        ambiguities = []
        output = []

        def eligible(word):
            return (
                word.isascii()
                and word.isalpha()
                and word == word.lower()
            )

        # Stage 1: Restore missing spaces.
        for token in normalized.split():

            if not eligible(token):
                output.append(token)
                continue

            if token in self.context.controlled_words:
                output.append(token)
                continue

            parts = self.split_word(token)

            if len(parts) > 1:
                changes.append({
                    "type": "spacing",
                    "original": token,
                    "corrected": " ".join(parts),
                })

            output.extend(parts)

        # Stage 2: Resolve unique nearest spelling candidates.
        for position, word in enumerate(output):

            if not eligible(word):
                continue

            if self.known(word):
                continue

            if word in self.context.controlled_words:
                continue

            candidates = self.spelling_candidates(word)

            if len(candidates) != 1:
                continue

            candidate, distance, frequency = candidates[0]

            ranked = self.context.rank_candidates(
                output, position, candidates
            )

            evidence = ranked[0]["evidence"]

            supported = (
                distance == 1
                and self.context.word_frequency(candidate) >= 3
            ) or any(count >= 5 for _, count in evidence)

            if len(word) >= 5 and supported:

                output[position] = candidate

                changes.append({
                    "type": "spelling",
                    "original": word,
                    "corrected": candidate,
                    "distance": distance,
                })

        # Stage 3: Contextual disambiguation.
        # Only compare candidates at the minimum edit distance.
        for _ in range(2):

            changed_in_pass = False

            for position, word in enumerate(output):

                if not eligible(word):
                    continue

                if self.known(word):
                    continue

                if word in self.context.controlled_words:
                    continue

                candidates = self.spelling_candidates(word)

                if not candidates:
                    continue

                ranked = self.context.rank_candidates(
                    output, position, candidates
                )

                best = ranked[0]

                margin = (
                    best["score"] - ranked[1]["score"]
                    if len(ranked) > 1
                    else float("inf")
                )

                strong_evidence = any(
                    count >= 5
                    for _, count in best["evidence"]
                )

                if (
                    margin >= 2.0
                    and strong_evidence
                    and best["visual_frequency"] >= 3
                ):

                    output[position] = best["word"]

                    changes.append({
                        "type": "contextual_spelling",
                        "original": word,
                        "corrected": best["word"],
                        "distance": best["edit_distance"],
                        "margin": (
                            round(margin, 3)
                            if len(ranked) > 1
                            else None
                        ),
                        "evidence": best["evidence"],
                    })

                    changed_in_pass = True

            if not changed_in_pass:
                break

        # Stage 4: Preserve unresolved words and offer suggestions.
        for position, word in enumerate(output):

            if not eligible(word):
                continue

            if self.known(word):
                continue

            if word in self.context.controlled_words:
                continue

            candidates = self.spelling_candidates(word)

            if not candidates:
                continue

            ranked = self.context.rank_candidates(
                output, position, candidates
            )

            ambiguities.append({
                "word": word,
                "alternatives": [
                    item["word"]
                    for item in ranked[:5]
                ],
            })

        corrected_query = " ".join(output)

        return {
            "original_query": original,
            "corrected_query": corrected_query,
            "changed": original != corrected_query,
            "changes": changes,
            "ambiguities": ambiguities,
            "processing_ms": round(
                (perf_counter() - started) * 1000, 3
            ),
        }


@lru_cache(maxsize=1)
def get_query_understanding():
    return QueryUnderstanding()
