"""Conservative acceptance of joint query corrections."""


class JointCorrectionConfidence:

    def __init__(self, corrector):

        self.corrector = corrector
        self.context = corrector.context

        self.min_margin = 3.0
        self.min_coverage = 0.75

    def candidate_evidence(self, candidate):

        words = candidate["words"]

        bigrams = [
            self.context.bigrams.get(
                f"{a} {b}", 0
            )
            for a, b in zip(words, words[1:])
        ]

        trigrams = [
            self.context.trigrams.get(
                " ".join(group), 0
            )
            for group in zip(
                words, words[1:], words[2:]
            )
        ]

        coverage = (
            sum(count >= 3 for count in bigrams)
            / len(bigrams)
            if bigrams else 0.0
        )

        all_visual = all(
            self.context.word_frequency(word) >= 3
            or word in self.context.controlled_words
            for word in words
        )

        incomplete = words[-1] in {
            "a", "an", "the", "of", "with",
            "under", "on", "in", "at", "to",
        }

        repeated_article = any(
            a in {"a", "an", "the"}
            and b in {"a", "an", "the"}
            for a, b in zip(words, words[1:])
        )

        return {
            "coverage": coverage,
            "all_visual": all_visual,
            "incomplete": incomplete,
            "repeated_article": repeated_article,
            "strong_phrase": (
                max(bigrams + trigrams + [0]) >= 10
            ),
        }

    def evaluate(self, text):

        candidates = self.corrector.correct_jointly(text)

        valid = []

        for candidate in candidates:

            evidence = self.candidate_evidence(candidate)

            if (
                evidence["incomplete"]
                or evidence["repeated_article"]
            ):
                continue

            valid.append((candidate, evidence))

        result = {
            "original": text,
            "corrected": text,
            "status": "unchanged",
            "suggestions": [],
            "margin": None,
            "reason": "insufficient_evidence",
        }

        if not valid:
            return result

        # Short unfamiliar tokens require exact character
        # preservation for automatic segmentation.
        if len(text) <= 8:

            exact_candidates = [
                (candidate, evidence)
                for candidate, evidence in valid
                if candidate["spelling_edits"] == 0
            ]

            if not exact_candidates:
                result["reason"] = (
                    "protected_short_unknown_token"
                )
                return result

            valid = exact_candidates

        best, evidence = valid[0]

        margin = (
            best["score"] - valid[1][0]["score"]
            if len(valid) > 1 else None
        )

        result["margin"] = margin

        supported = (
            evidence["all_visual"]
            and evidence["coverage"] >= self.min_coverage
            and evidence["strong_phrase"]
        )

        if not supported:
            return result

        result["suggestions"] = [
            candidate["text"]
            for candidate, ev in valid[:3]
            if ev["all_visual"]
            and ev["coverage"] >= self.min_coverage
        ]

        edit_ratio = (
            best["spelling_edits"] / len(text)
        )

        confident = (
            margin is not None
            and margin >= self.min_margin
            and best["spelling_edits"] <= 2
            and edit_ratio <= 0.15
        )

        if confident:

            result["corrected"] = best["text"]
            result["status"] = "corrected"
            result["reason"] = "strong_contextual_evidence"

        else:

            result["status"] = "suggestion"
            result["reason"] = "ambiguous_or_complex_correction"

        return result
