"""Visual-domain contextual scoring for query correction."""

import json
import math

from pathlib import Path
from functools import lru_cache


class VisualQueryContext:

    def __init__(self):

        base = Path(__file__).resolve().parent / "data"

        vocabulary_path = base / "visual_query_vocabulary.json"
        phrases_path = base / "visual_query_phrases.json"

        vocabulary = (
            json.loads(vocabulary_path.read_text(encoding="utf-8"))
            if vocabulary_path.is_file()
            else {"unigrams": {}, "controlled_words": []}
        )

        phrases = (
            json.loads(phrases_path.read_text(encoding="utf-8"))
            if phrases_path.is_file()
            else {"bigrams": {}, "trigrams": {}}
        )

        self.unigrams = vocabulary["unigrams"]
        self.bigrams = phrases["bigrams"]
        self.trigrams = phrases["trigrams"]

        self.controlled_words = set(
            vocabulary["controlled_words"]
        )

    def word_frequency(self, word):
        return self.unigrams.get(word, 0)

    def phrase_frequency(self, phrase):

        size = len(phrase.split())

        if size == 2:
            return self.bigrams.get(phrase, 0)

        if size == 3:
            return self.trigrams.get(phrase, 0)

        return 0

    def score_candidate(
        self,
        words,
        position,
        candidate,
        edit_distance,
        general_frequency,
    ):

        tokens = list(words)
        tokens[position] = candidate

        unigram_score = math.log1p(
            self.word_frequency(candidate)
        )

        general_score = math.log1p(
            general_frequency
        )

        bigram_score = 0.0
        trigram_score = 0.0
        evidence = []

        for size in (2, 3):

            start = max(0, position - size + 1)
            end = min(position + 1, len(tokens) - size + 1)

            for i in range(start, end):

                phrase = " ".join(tokens[i:i + size])
                count = self.phrase_frequency(phrase)

                if count:
                    evidence.append((phrase, count))

                if size == 2:
                    bigram_score += math.log1p(count)
                else:
                    trigram_score += math.log1p(count)

        score = (
            0.35 * unigram_score
            + 0.15 * general_score
            + 0.8 * bigram_score
            + 1.5 * trigram_score
            - 2.0 * edit_distance
        )

        return {
            "word": candidate,
            "score": round(score, 6),
            "edit_distance": edit_distance,
            "visual_frequency": self.word_frequency(candidate),
            "evidence": evidence,
        }

    def rank_candidates(self, words, position, candidates):

        ranked = [
            self.score_candidate(
                words,
                position,
                word,
                distance,
                frequency,
            )
            for word, distance, frequency in candidates
        ]

        return sorted(
            ranked,
            key=lambda item: item["score"],
            reverse=True,
        )


@lru_cache(maxsize=1)
def get_visual_query_context():
    return VisualQueryContext()
