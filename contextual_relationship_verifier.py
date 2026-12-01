from semantic_relationship_evidence import (
    evaluate_predicate,
)

from semantic_relationship_geometry import (
    relationship_geometry,
)

from semantic_object_classifier import (
    classify_object,
)


INTERIOR_CATEGORIES = {
    "container",
    "enclosed_space",
    "building",
}

AMBIGUOUS_INTERIOR_CATEGORIES = {
    "travel_surface",
    "atmospheric_region",
    "location",
    "liquid",
}


def verify_contextual_relationship(
    requested,
    observed,
    subject,
    target,
    reversed_direction=False,
):

    predicate = evaluate_predicate(
        requested,
        observed,
        reversed_direction=reversed_direction,
    )

    subject_semantics = classify_object(subject)
    target_semantics = classify_object(target)

    geometry = relationship_geometry(
        subject.get("bbox"),
        target.get("bbox"),
    )

    subject_categories = set(
        subject_semantics["categories"]
    )

    target_categories = set(
        target_semantics["categories"]
    )

    result = {
        "status": predicate["status"],
        "confirmed": predicate["confirmed"],
        "reason": predicate["reason"],
        "predicate_evidence": predicate,
        "subject_semantics": subject_semantics,
        "target_semantics": target_semantics,
        "geometry": geometry,
    }

    def finish(status, reason):

        result["status"] = status
        result["confirmed"] = status == "confirmed"
        result["reason"] = reason

        return result

    if reversed_direction:
        return result

    relation = predicate["requested"]

    if relation == "inside":

        if (
            not predicate["confirmed"]
            and predicate["reason"]
            != "containment_requires_context"
        ):
            return result

        if target_semantics["status"] != "classified":

            return finish(
                "uncertain",
                "unknown_or_ambiguous_target_semantics",
            )

        if target_categories.intersection(
            AMBIGUOUS_INTERIOR_CATEGORIES
        ):

            return finish(
                "uncertain",
                "ambiguous_spatial_region",
            )

        if not target_categories.intersection(
            INTERIOR_CATEGORIES
        ):

            return finish(
                "uncertain",
                "interior_not_established",
            )

        if not geometry["available"]:

            return finish(
                "uncertain",
                "missing_containment_geometry",
            )

        if (
            geometry["subject_containment"] >= 0.75
            and geometry["subject_center_inside_target"]
            and geometry["subject_target_area_ratio"] < 0.95
        ):

            return finish(
                "confirmed",
                "compatible_containment_evidence",
            )

        return finish(
            "uncertain",
            "insufficient_containment_geometry",
        )

    if relation == "on" and predicate["confirmed"]:

        if (
            "body_part" in subject_categories
            and "organism" in target_categories
        ):

            return finish(
                "uncertain",
                "possible_body_part_membership",
            )

    return result
