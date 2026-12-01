"""Conservative visual relationship evidence evaluation."""

from caption_visual_evidence import (
    evaluate_caption_evidence,
)

from semantic_relationship_geometry import (
    relationship_geometry,
)

from semantic_relationship_evidence import (
    canonical_relation,
)

from scene_vocabulary import object_matches

from spatial_geometry_evidence import (
    evaluate_spatial_geometry,
)


def evaluate_combined_evidence(
    subject,
    predicate,
    target,
    caption,
    detections,
    confidence_threshold=0.50,
):

    predicate = canonical_relation(predicate)

    caption_evidence = evaluate_caption_evidence(
        subject,
        predicate,
        target,
        caption,
    )

    result = {
        "status": "uncertain",
        "supported": False,
        "reason": "insufficient_visual_evidence",
        "source": "caption_and_detection",
        "caption_evidence": caption_evidence,
        "subject_detection": None,
        "target_detection": None,
        "geometry": None,
    }

    if caption_evidence["status"] == "conflicting":

        result["status"] = "conflicting"
        result["reason"] = "conflicting_caption"

        return result

    if caption_evidence["status"] != "supported":

        result["reason"] = "caption_not_supportive"

        return result

    objects = detections.get("detections", [])

    def find_matches(name):

        return sorted(
            [
                item for item in objects
                if object_matches(
                    name,
                    item["category"],
                )
                and item["confidence"]
                >= confidence_threshold
            ],
            key=lambda item: item["confidence"],
            reverse=True,
        )

    subjects = find_matches(subject)
    targets = find_matches(target)

    if not subjects or not targets:

        result["reason"] = (
            "incomplete_object_corroboration"
        )

        return result

    # Avoid ambiguous instance assignments.
    if len(subjects) != 1 or len(targets) != 1:

        result["reason"] = "ambiguous_instances"

        return result

    first = subjects[0]
    second = targets[0]

    result["subject_detection"] = first
    result["target_detection"] = second

    if first["detection_id"] == second["detection_id"]:

        result["reason"] = "same_detected_instance"

        return result

    geometry = relationship_geometry(
        first["bbox"],
        second["bbox"],
    )

    result["geometry"] = geometry

    if not geometry.get("available"):

        result["reason"] = "geometry_unavailable"

        return result

    spatial = evaluate_spatial_geometry(
        predicate,
        first["bbox"],
        second["bbox"],
    )

    result["spatial_evidence"] = spatial

    if spatial["status"] == "contradicted":

        result["status"] = "conflicting"
        result["reason"] = "contradictory_geometry"

        return result

    if geometry.get("iou", 0) >= 0.95:

        result["reason"] = "indistinguishable_instances"

        return result

    # Initially authorize only spatial relationships
    # independently supported by geometry.
    if spatial["status"] == "supported":

        result["status"] = "supported"
        result["supported"] = True
        result["reason"] = (
            "caption_and_geometry_supported"
        )

        return result

    # Caption and object agreement is useful evidence,
    # but not independent proof of the relationship.
    result["status"] = "corroborated"
    result["reason"] = (
        "caption_and_objects_agree"
    )

    return result
