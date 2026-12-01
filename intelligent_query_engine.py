"""Unified offline intelligent query understanding."""

from functools import lru_cache
from time import perf_counter
from copy import deepcopy

from query_understanding import get_query_understanding
from visual_query_segmentation import VisualQuerySegmenter
from joint_query_correction import JointQueryCorrector
from joint_correction_confidence import JointCorrectionConfidence
from query_grammar import get_query_grammar


class IntelligentQueryEngine:

    def __init__(self):

        self.spelling = get_query_understanding()

        self.segmenter = VisualQuerySegmenter(
            self.spelling.sym
        )

        self.joint = JointQueryCorrector(
            self.spelling.sym
        )

        self.confidence = JointCorrectionConfidence(
            self.joint
        )

        self.grammar = get_query_grammar()

    @lru_cache(maxsize=2048)
    def _analyse(self, query):

        normalized = " ".join(query.split())

        result = {
            "original_query": query,
            "effective_query": normalized,
            "status": "unchanged",
            "method": "none",
            "changes": [],
            "suggestions": [],
        }

        if not normalized:
            return result

        def add_suggestion(text, kind):

            if text == result["effective_query"]:
                return

            if any(
                item["query"] == text
                for item in result["suggestions"]
            ):
                return

            result["suggestions"].append({
                "query": text,
                "type": kind,
            })

        # Protect excessively long inputs.
        if len(normalized) > 200:
            return result

        single_token = (
            normalized.isascii()
            and normalized.isalpha()
            and normalized.islower()
        )

        if single_token:

            if not self.segmenter.valid_word(normalized):

                # Evaluate spacing-only and joint correction.
                spacing = self.segmenter.evaluate(
                    normalized
                )

                joint = self.confidence.evaluate(
                    normalized
                )

                safe_spacing = (
                    spacing["status"] == "corrected"
                    and spacing.get("coverage", 0) == 1.0
                    and len(normalized) <= 8
                    and spacing["corrected"].replace(" ", "")
                    == normalized
                    and (
                        joint["status"] == "unchanged"
                        or (
                            joint["status"] == "suggestion"
                            and joint["suggestions"]
                            == [spacing["corrected"]]
                        )
                    )
                )

                if safe_spacing:

                    result["effective_query"] = (
                        spacing["corrected"]
                    )

                    result["status"] = "corrected"
                    result["method"] = "safe_segmentation"

                elif joint["status"] == "corrected":

                    result["effective_query"] = (
                        joint["corrected"]
                    )

                    result["status"] = "corrected"
                    result["method"] = "joint"

                elif spacing["status"] == "corrected":

                    # Do not override ambiguous spelling
                    # evidence with spacing-only output.
                    if joint["status"] == "suggestion":

                        result["status"] = "suggestion"
                        result["method"] = "joint"

                    else:

                        result["effective_query"] = (
                            spacing["corrected"]
                        )

                        result["status"] = "corrected"
                        result["method"] = "segmentation"

                elif joint["status"] == "suggestion":

                    result["status"] = "suggestion"
                    result["method"] = "joint"

                if joint["status"] == "suggestion":

                    for text in joint["suggestions"]:

                        add_suggestion(
                            text,
                            "joint_correction",
                        )

                # Standalone spelling correction.
                if result["status"] == "unchanged":

                    spelling = self.spelling.process(
                        normalized
                    )

                    corrected = spelling[
                        "corrected_query"
                    ]

                    # Avoid bypassing segmentation
                    # confidence through the legacy engine.
                    if (
                        corrected != normalized
                        and " " not in corrected
                    ):

                        result["effective_query"] = (
                            corrected
                        )

                        result["status"] = "corrected"
                        result["method"] = "spelling"

                        result["changes"] = (
                            spelling["changes"]
                        )

        else:

            spelling = self.spelling.process(
                normalized
            )

            corrected = spelling["corrected_query"]

            if corrected != normalized:

                result["effective_query"] = corrected
                result["status"] = "corrected"
                result["method"] = "contextual_spelling"
                result["changes"] = spelling["changes"]

            for ambiguity in spelling["ambiguities"]:

                word = ambiguity.get("word", "")

                for alternative in ambiguity.get(
                    "alternatives", []
                )[:3]:

                    if isinstance(alternative, dict):
                        alternative = alternative.get(
                            "word", ""
                        )

                    if not isinstance(alternative, str):
                        continue

                    if not word or not alternative:
                        continue

                    words = corrected.split()

                    if word not in words:
                        continue

                    position = words.index(word)
                    words[position] = alternative

                    add_suggestion(
                        " ".join(words),
                        "spelling",
                    )

        # Grammar never changes the effective query.
        effective = result["effective_query"]

        if " " in effective:

            for item in self.grammar.suggest(effective):

                add_suggestion(
                    item["query"],
                    "grammar_or_intent",
                )

        result["suggestions"] = (
            result["suggestions"][:3]
        )

        if (
            result["suggestions"]
            and result["status"] == "unchanged"
        ):
            result["status"] = "suggestion"

        return result

    def process(self, query):

        started = perf_counter()

        result = deepcopy(
            self._analyse(str(query))
        )

        result["processing_ms"] = round(
            (perf_counter() - started) * 1000,
            3,
        )

        return result


@lru_cache(maxsize=1)
def get_intelligent_query_engine():

    return IntelligentQueryEngine()
