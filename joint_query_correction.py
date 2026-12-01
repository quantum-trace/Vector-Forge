"""Joint spelling and spacing candidate generation."""

import math
from functools import lru_cache

from symspellpy import Verbosity

from visual_query_segmentation import VisualQuerySegmenter


class JointQueryCorrector(VisualQuerySegmenter):

    def __init__(self, spelling_engine):

        super().__init__(spelling_engine)

        self.beam_width = 16
        self.max_input_length = 60
        self.max_word_length = 24
        self.max_total_edits = 4
        self.max_candidates_per_token = 8

    @lru_cache(maxsize=8192)
    def token_candidates(self, token):

        exact = self.valid_word(token)

        if exact and (
            len(token) <= 3
            or token in self.context.controlled_words
            or self.context.word_frequency(token) >= 1000
        ):
            return ((token, 0),)

        if len(token) < 3:
            return ()

        max_distance = 1 if len(token) < 5 else 2

        if exact:
            max_distance = 1

        suggestions = self.sym.lookup(
            token,
            Verbosity.ALL if exact else Verbosity.CLOSEST,
            max_edit_distance=max_distance,
        )

        visual_candidates = [
            (item.term, item.distance)
            for item in suggestions
            if len(item.term) >= 2
            and (
                self.context.word_frequency(item.term) >= 3
                or item.term in self.context.controlled_words
            )
        ]

        if exact:
            visual_candidates.append((token, 0))

        visual_candidates = list(set(visual_candidates))

        visual_candidates.sort(
            key=lambda item: (
                item[1],
                -self.context.word_frequency(item[0]),
                item[0],
            )
        )

        return tuple(
            visual_candidates[:self.max_candidates_per_token]
        )

    @lru_cache(maxsize=8192)
    def character_adjustment(self, original, candidate):

        if original == candidate:
            return 0.0

        def subsequence(short, long):

            iterator = iter(long)

            return all(
                any(char == item for item in iterator)
                for char in short
            )

        score = 0.0

        # Reward insertion-only corrections.
        if (
            len(candidate) > len(original)
            and subsequence(original, candidate)
        ):
            score += 3.0

        # Penalize deletion-only corrections.
        elif (
            len(original) > len(candidate)
            and subsequence(candidate, original)
        ):
            score -= 3.0

        # Penalize replacement errors.
        elif len(original) == len(candidate):

            mismatches = sum(
                a != b
                for a, b in zip(original, candidate)
            )

            if mismatches == 1:
                score -= 4.0

        return score

    def joint_transition_score(self, previous, word):

        score = self.transition_score(previous, word)

        visual_frequency = self.context.word_frequency(word)

        if (
            visual_frequency < 3
            and word not in self.context.controlled_words
        ):
            score -= 6.0

        if previous:

            bigram = f"{previous[-1]} {word}"
            count = self.context.bigrams.get(bigram, 0)

            if count < 3:
                score -= 3.0

        if len(previous) >= 2:

            trigram = " ".join((*previous[-2:], word))
            count = self.context.trigrams.get(trigram, 0)

            score += 1.2 * math.log1p(count)

        return score

    @lru_cache(maxsize=2048)
    def correct_jointly(self, text):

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
        states[0] = [(0.0, (), 0)]

        for start in range(size):

            if not states[start]:
                continue

            current = sorted(
                states[start],
                key=lambda item: item[0],
                reverse=True,
            )[:self.beam_width]

            end_limit = min(
                size,
                start + self.max_word_length,
            )

            for end in range(start + 1, end_limit + 1):

                token = text[start:end]

                candidates = self.token_candidates(token)

                for word, edits in candidates:

                    for score, words, total_edits in current:

                        new_edits = total_edits + edits

                        if new_edits > self.max_total_edits:
                            continue

                        new_score = (
                            score
                            + self.joint_transition_score(words, word)
                            - 14.0 * edits
                            + self.character_adjustment(
                                token, word
                            )
                        )

                        # Penalize unsupported internal
                        # single-letter word boundaries.
                        if (
                            words
                            and len(word) == 1
                            and end < size
                            and total_edits > 0
                        ):
                            previous_pair = (
                                f"{words[-1]} {word}"
                            )

                            if len(words) >= 2:
                                previous_trigram = " ".join(
                                    (*words[-2:], word)
                                )

                                evidence = (
                                    self.context.trigrams.get(
                                        previous_trigram, 0
                                    )
                                )
                            else:
                                evidence = (
                                    self.context.bigrams.get(
                                        previous_pair, 0
                                    )
                                )

                            if evidence < 3:
                                new_score -= 8.0

                        states[end].append((
                            new_score,
                            words + (word,),
                            new_edits,
                        ))

        ranked = sorted(
            states[size],
            key=lambda item: item[0],
            reverse=True,
        )

        results = []
        seen = set()

        for score, words, edits in ranked:

            if len(words) < 2 or words in seen:
                continue

            seen.add(words)

            results.append({
                "text": " ".join(words),
                "words": words,
                "score": round(score, 4),
                "spelling_edits": edits,
            })

            if len(results) >= 5:
                break

        return results
