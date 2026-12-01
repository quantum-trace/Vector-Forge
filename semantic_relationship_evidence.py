from scene_vocabulary import (
    canonical_relation,
    normalize_text,
    relation_matches,
)

SYMMETRIC_RELATIONS = {
    "next to",
    "near",
}

INVERSE_RELATIONS = {
    "above": "below",
    "below": "above",
    "behind": "in front of",
    "in front of": "behind",
}

AMBIGUOUS_CONTAINMENT = {
    "in",
    "within",
    "walking in",
    "walks in",
}


def evaluate_predicate(
    requested,
    observed,
    reversed_direction=False,
):

    requested_raw = normalize_text(requested)
    observed_raw = normalize_text(observed)

    requested = canonical_relation(requested_raw)
    observed = canonical_relation(observed_raw)

    result = {
        "status": "uncertain",
        "confirmed": False,
        "reason": "insufficient_evidence",
        "requested": requested,
        "observed": observed,
        "reversed_direction": reversed_direction,
    }

    def finish(status, reason):

        result["status"] = status
        result["confirmed"] = status == "confirmed"
        result["reason"] = reason

        return result

    if not requested or not observed:

        return finish(
            "uncertain",
            "missing_predicate",
        )

    if reversed_direction:

        if (
            requested in SYMMETRIC_RELATIONS
            and requested == observed
        ):

            return finish(
                "confirmed",
                "symmetric_relationship",
            )

        if INVERSE_RELATIONS.get(requested) == observed:

            return finish(
                "confirmed",
                "inverse_relationship",
            )

        if relation_matches(requested, observed):

            return finish(
                "uncertain",
                "reverse_evidence",
            )

        return finish(
            "uncertain",
            "unmatched_reverse_relationship",
        )

    if (
        requested == "inside"
        and observed_raw in AMBIGUOUS_CONTAINMENT
    ):

        return finish(
            "uncertain",
            "containment_requires_context",
        )

    if relation_matches(requested, observed):

        return finish(
            "confirmed",
            "compatible_forward_relationship",
        )

    return finish(
        "uncertain",
        "unmatched_relationship",
    )
