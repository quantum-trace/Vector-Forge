"""Object-level standalone action evidence matching."""

from scene_action_vocabulary import (
    canonical_action,
    action_matches,
)


def match_object_actions(obj, specification):

    required_actions = specification.get(
        "actions", []
    )

    observed_attributes = obj.get(
        "attributes", []
    )

    matched_actions = []
    unconfirmed_actions = []
    evidence = []

    for requested in required_actions:

        canonical = canonical_action(requested)

        matches = [
            observed
            for observed in observed_attributes
            if action_matches(requested, observed)
        ]

        if canonical is not None and matches:

            matched_actions.append(canonical)

            evidence.append({
                "action": canonical,
                "source": "object_attribute",
                "observed": matches,
                "object_id": obj.get("object_id"),
            })

        else:

            unconfirmed_actions.append(
                canonical or requested
            )

    if not required_actions:
        status = "not_required"

    elif not unconfirmed_actions:
        status = "confirmed"

    elif matched_actions:
        status = "partial"

    else:
        status = "unconfirmed"

    return {
        "object_id": obj.get("object_id"),
        "status": status,
        "matched_actions": matched_actions,
        "unconfirmed_actions": unconfirmed_actions,
        "evidence": evidence,
        "total_required": len(required_actions),
        "total_matched": len(matched_actions),
        "confirmed": not unconfirmed_actions,
    }
