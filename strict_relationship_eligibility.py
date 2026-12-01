"""Conservative relationship eligibility policy."""

import re


RELATION_PATTERN = re.compile(
    r"\b("
    r"on|under|underneath|beneath|above|below|"
    r"inside|within|in|behind|beside|near|"
    r"next\s+to|in\s+front\s+of|"
    r"rid(?:e|es|ing)|"
    r"hold(?:s|ing)?|"
    r"carr(?:y|ies|ying)|"
    r"wear(?:s|ing)?|"
    r"pull(?:s|ing)?|"
    r"push(?:es|ing)?|"
    r"chas(?:e|es|ing)|"
    r"catch(?:es|ing)?|"
    r"eat(?:s|ing)?|"
    r"support(?:s|ing)?"
    r")\b",
    re.IGNORECASE,
)


def requires_relationship_verification(profile):

    specification = (
        profile.get("specification") or {}
    )

    if specification.get("relationships"):
        return True

    if profile.get("relationship_count", 0) > 0:
        return True

    query = profile.get("query", "")

    # Conservative fallback for relationship-like
    # queries that the structured parser may miss.

    return bool(RELATION_PATTERN.search(query))


def evaluate_relationship_eligibility(
    profile,
    scene_evidence=None,
    caption_evidence=None,
    force_strict=False,
):

    required = (
        force_strict
        or requires_relationship_verification(profile)
    )

    result = {
        "required": required,
        "eligible": False,
        "status": "withheld",
        "reason": None,
        "evidence_source": None,
    }

    def finish(eligible, status, reason, source=None):

        result.update({
            "eligible": eligible,
            "status": status,
            "reason": reason,
            "evidence_source": source,
        })

        return result

    if not required:

        return finish(
            True,
            "not_required",
            "non_relational_query",
        )

    if not profile.get("scene_supported"):

        return finish(
            False,
            "withheld",
            "unsupported_relationship_query",
        )

    if not profile.get("relationship_count", 0):

        return finish(
            False,
            "withheld",
            "relationship_not_structurally_parsed",
        )

    if caption_evidence is not None:

        if caption_evidence.get("status") == "conflicting":

            return finish(
                False,
                "withheld",
                "conflicting_caption_evidence",
                "generated_caption",
            )

        if caption_evidence.get("reason") in {
            "competing_caption_relationship",
            "mixed_caption_evidence",
        }:

            return finish(
                False,
                "withheld",
                "unresolved_caption_relationship",
                "generated_caption",
            )

    if scene_evidence is None:

        return finish(
            False,
            "withheld",
            "missing_relationship_evidence",
        )

    if (
        scene_evidence.get("status") == "confirmed"
        and scene_evidence.get("confirmed") is True
        and scene_evidence.get("scene_score") == 1.0
    ):

        return finish(
            True,
            "annotation_confirmed",
            "structured_relationship_confirmed",
            "scene_graph",
        )

    return finish(
        False,
        "withheld",
        "scene_" + str(
            scene_evidence.get("status", "unknown")
        ),
        "scene_graph",
    )
