"""Conservative directional relationship verification."""

from scene_vocabulary import (
    canonical_relation,
    object_matches,
    relation_matches,
)

from caption_relationship_extractor import (
    extract_relationships,
)


DIRECTIONAL_RELATIONS = {
    "on",
    "under",
    "above",
    "below",
    "inside",
    "behind",
    "in front of",
    "sitting on",
    "standing on",
    "lying on",
    "resting on",
    "perched on",
    "sleeping on",
    "standing under",
    "sitting under",
    "riding",
    "holding",
    "wearing",
    "carrying",
    "chasing",
    "pulling",
    "pushing",
    "catching",
    "eating",
}


SYMMETRIC_RELATIONS = {
    "next to",
    "near",
}


def verify_relationship(
    subject,
    predicate,
    target,
    evidence,
):

    predicate = canonical_relation(predicate)

    matches = []
    reverse_matches = []

    for relation in evidence:

        if not relation_matches(
            predicate,
            relation["predicate"],
        ):
            continue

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

        if forward:
            matches.append(relation)

        elif reverse:

            if predicate in SYMMETRIC_RELATIONS:
                matches.append(relation)

            elif predicate in DIRECTIONAL_RELATIONS:
                reverse_matches.append(relation)

    if matches:
        status = "confirmed"

    elif reverse_matches:
        status = "reverse_evidence"

    else:
        status = "uncertain"

    return {
        "status": status,
        "confirmed": bool(matches),
        "requested": {
            "subject": subject,
            "predicate": predicate,
            "object": target,
        },
        "matching_evidence": matches,
        "reverse_evidence": reverse_matches,
    }


def verify_caption(
    subject,
    predicate,
    target,
    caption,
):

    evidence = extract_relationships(caption)

    result = verify_relationship(
        subject,
        predicate,
        target,
        evidence,
    )

    result["caption"] = caption
    result["extracted_relationships"] = evidence

    return result
