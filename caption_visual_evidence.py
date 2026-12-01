"""Directional evidence from image-generated captions."""

from scene_vocabulary import (
    canonical_relation,
    object_matches,
)

from caption_relationship_extractor import (
    extract_relationships,
)

from action_relationship_disambiguation import (
    evaluate_action_relationship,
)


def evaluate_caption_evidence(
    subject,
    predicate,
    target,
    caption,
):

    predicate = canonical_relation(predicate)

    result = {
        "status": "uncertain",
        "reason": "insufficient_caption_evidence",
        "source": "generated_caption",
        "caption": caption,
        "matching_evidence": [],
        "reverse_evidence": [],
        "competing_evidence": [],
        "extracted_relationships": [],
    }

    if not isinstance(caption, str):
        return result

    if not caption.strip():
        return result

    relationships = extract_relationships(caption)

    result["extracted_relationships"] = relationships

    for relation in relationships:

        observed = canonical_relation(
            relation["predicate"]
        )

        forward = (
            object_matches(
                subject,
                relation["subject"],
            )
            and object_matches(
                target,
                relation["object"],
            )
        )

        reverse = (
            object_matches(
                subject,
                relation["object"],
            )
            and object_matches(
                target,
                relation["subject"],
            )
        )

        # Ambiguous role assignments cannot
        # establish directional evidence.

        if forward and reverse:
            continue

        if not forward and not reverse:
            continue

        evidence = evaluate_action_relationship(
            predicate,
            observed,
            reversed_direction=reverse,
        )

        if evidence["confirmed"]:

            result["matching_evidence"].append(
                relation
            )

        elif reverse:

            forward_evidence = (
                evaluate_action_relationship(
                    predicate,
                    observed,
                    reversed_direction=False,
                )
            )

            if forward_evidence["confirmed"]:

                result["reverse_evidence"].append(
                    relation
                )

        elif forward:

            result["competing_evidence"].append(
                relation
            )

    matching = result["matching_evidence"]
    reversed_matches = result["reverse_evidence"]
    competing = result["competing_evidence"]

    if matching and (reversed_matches or competing):

        result["status"] = "uncertain"
        result["reason"] = "mixed_caption_evidence"

    elif matching:

        result["status"] = "supported"
        result["reason"] = "compatible_caption_relationship"

    elif reversed_matches:

        result["status"] = "conflicting"
        result["reason"] = "reverse_caption_relationship"

    elif competing:

        result["status"] = "uncertain"
        result["reason"] = "competing_caption_relationship"

    return result
