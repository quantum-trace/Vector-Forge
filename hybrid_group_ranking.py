"""Rank verified duplicate groups using hybrid relevance."""

from copy import deepcopy
import math


def ranking_key(item):

    score = float(item["hybrid_score"])
    blip = float(item["blip_score"])
    clip = float(item["clip_similarity"])

    if not all(
        math.isfinite(value)
        for value in (score, blip, clip)
    ):
        raise ValueError("Invalid ranking score")

    return (-score, -blip, -clip)


def rank_hybrid_groups(groups):

    ranked_groups = []

    for group in groups:

        original = deepcopy(
            group["representative"]
        )

        variants = deepcopy(
            group.get("variants", [])
        )

        members = [original] + variants

        members = [
            item for item in members
            if item.get("accepted", False)
        ]

        if not members:
            continue

        members.sort(key=ranking_key)

        representative = members[0]

        original_id = original["image_id"]

        promoted = (
            representative["image_id"]
            != original_id
        )

        representative.pop(
            "relationship", None
        )

        remaining = members[1:]

        if promoted:

            # Existing relationships were measured
            # against the original representative.
            # Do not imply new pairwise classifications.

            for variant in remaining:

                previous = variant.pop(
                    "relationship", None
                )

                if previous is not None:

                    variant[
                        "original_relationship"
                    ] = previous

                variant["relationship"] = (
                    "related_variant"
                )

        result = deepcopy(group)

        result.update({
            "representative": representative,
            "variants": remaining,
            "original_representative_id": original_id,
            "representative_changed": promoted,
            "hybrid_score": representative[
                "hybrid_score"
            ],
        })

        ranked_groups.append(result)

    ranked_groups.sort(
        key=lambda group: ranking_key(
            group["representative"]
        )
    )

    return ranked_groups
