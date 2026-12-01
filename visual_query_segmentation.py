"""Bounded visual-domain word segmentation."""

import math
from functools import lru_cache

from visual_query_context import get_visual_query_context


class VisualQuerySegmenter:

    def __init__(self, spelling_engine):

        self.sym = spelling_engine
        self.context = get_visual_query_context()

        self.max_word_length = 24
        self.max_input_length = 100
        self.beam_width = 12

    def valid_word(self, word):

        if len(word) == 1:
            return word in {"a", "i"}

        return (
            word in self.sym.words
            or word in self.context.controlled_words
        )

    def word_score(self, word):

        visual = self.context.word_frequency(word)
        general = self.sym.words.get(word, 0)

        return (
            0.65 * math.log1p(visual)
            + 0.15 * math.log1p(general)
            - 12.0
        )

    def transition_score(self, previous, word):

        score = self.word_score(word)

        if previous:

            bigram = f"{previous[-1]} {word}"

            score += (
                0.8 * math.log1p(
                    self.context.bigrams.get(bigram, 0)
                )
            )

        if len(previous) >= 2:

            trigram = " ".join(
                (*previous[-2:], word)
            )

            score += (
                0.6 * math.log1p(
                    self.context.trigrams.get(trigram, 0)
                )
            )

        # Penalize unnecessary splitting of intact words.
        if previous:

            joined = previous[-1] + word

            if (
                len(previous[-1]) >= 2
                and len(word) >= 2
                and joined in self.sym.words
                and self.context.word_frequency(joined) >= 20
            ):
                score -= 15.0

        return score

    @lru_cache(maxsize=4096)
    def segment(self, text):

        if (
            len(text) < 6
            or len(text) > self.max_input_length
            or not text.isascii()
            or not text.isalpha()
            or text != text.lower()
            or self.valid_word(text)
        ):
            return []

        size = len(text)

        states = [[] for _ in range(size + 1)]
        states[0] = [(0.0, ())]

        for start in range(size):

            if not states[start]:
                continue

            states[start].sort(
                key=lambda item: item[0],
                reverse=True,
            )

            current = states[start][:self.beam_width]

            end_limit = min(
                size,
                start + self.max_word_length,
            )

            for end in range(start + 1, end_limit + 1):

                word = text[start:end]

                if not self.valid_word(word):
                    continue

                for score, words in current:

                    new_score = (
                        score
                        + self.transition_score(words, word)
                    )

                    states[end].append(
                        (new_score, words + (word,))
                    )

        ranked = sorted(
            states[size],
            key=lambda item: item[0],
            reverse=True,
        )

        results = []
        seen = set()

        for score, words in ranked:

            if len(words) < 2 or words in seen:
                continue

            seen.add(words)

            results.append({
                "text": " ".join(words),
                "words": words,
                "score": round(score, 4),
            })

            if len(results) >= 5:
                break

        return results


    def evaluate(self, text):

        candidates = self.segment(text)

        if not candidates:
            return {
                "original": text,
                "corrected": text,
                "status": "unchanged",
                "candidates": [],
            }

        best = candidates[0]
        words = best["words"]

        bigram_counts = [
            self.context.bigrams.get(
                f"{a} {b}", 0
            )
            for a, b in zip(words, words[1:])
        ]

        trigram_counts = [
            self.context.trigrams.get(
                " ".join(group), 0
            )
            for group in zip(
                words,
                words[1:],
                words[2:],
            )
        ]

        supported_pairs = sum(
            count >= 3
            for count in bigram_counts
        )

        coverage = (
            supported_pairs / len(bigram_counts)
            if bigram_counts else 0.0
        )

        margin = (
            best["score"] - candidates[1]["score"]
            if len(candidates) > 1
            else None
        )

        all_visual = all(
            self.context.word_frequency(word) >= 3
            or word in self.context.controlled_words
            for word in words
        )

        strong_phrase = (
            max(bigram_counts + trigram_counts + [0])
            >= 10
        )

        confident = (
            all_visual
            and coverage >= 0.75
            and strong_phrase
            and (margin is None or margin >= 3.0)
        )

        return {
            "original": text,
            "corrected": best["text"] if confident else text,
            "status": (
                "corrected" if confident else "suggestion"
            ),
            "suggestion": best["text"],
            "margin": margin,
            "coverage": round(coverage, 3),
            "bigram_counts": bigram_counts,
            "trigram_counts": trigram_counts,
            "candidates": candidates,
        }
