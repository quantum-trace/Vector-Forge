"""Conservative spatial relationship geometry evidence."""

from scene_vocabulary import canonical_relation

from semantic_relationship_geometry import (
    normalize_bbox,
    relationship_geometry,
)


def evaluate_spatial_geometry(
    predicate,
    subject_bbox,
    target_bbox,
):

    predicate = canonical_relation(predicate)

    result = {
        "predicate": predicate,
        "status": "uncertain",
        "reason": "geometry_not_decisive",
        "geometry": None,
        "source": "bounding_box_geometry",
    }

    subject = normalize_bbox(subject_bbox)
    target = normalize_bbox(target_bbox)

    if subject is None or target is None:

        result["reason"] = "invalid_bbox"

        return result

    geometry = relationship_geometry(
        subject_bbox,
        target_bbox,
    )

    result["geometry"] = geometry

    ax, ay, aw, ah = subject
    bx, by, bw, bh = target

    def finish(status, reason):

        result["status"] = status
        result["reason"] = reason

        return result

    if geometry["iou"] >= 0.999999:

        return finish(
            "uncertain",
            "indistinguishable_boxes",
        )

    # Image coordinates increase downwards.

    tolerance = 0.05 * min(ah, bh)

    subject_above = (
        ay + ah <= by + tolerance
    )

    subject_below = (
        by + bh <= ay + tolerance
    )

    if predicate == "above":

        if subject_below:
            return finish(
                "contradicted",
                "subject_entirely_below_target",
            )

        if subject_above:
            return finish(
                "supported",
                "subject_entirely_above_target",
            )

    elif predicate in {"below", "under"}:

        if subject_above:
            return finish(
                "contradicted",
                "subject_entirely_above_target",
            )

        if subject_below and predicate == "below":
            return finish(
                "supported",
                "subject_entirely_below_target",
            )

    elif predicate == "inside":

        if geometry["subject_containment"] == 0:

            return finish(
                "contradicted",
                "disjoint_bounding_boxes",
            )

        if (
            geometry["subject_containment"] >= 0.95
            and geometry["subject_center_inside_target"]
            and geometry["subject_target_area_ratio"] < 0.95
        ):

            return finish(
                "supported",
                "strong_projected_containment",
            )

    # Bounding boxes cannot independently establish
    # carrying, holding, wearing, riding, surface
    # contact, or three-dimensional depth ordering.

    return result
