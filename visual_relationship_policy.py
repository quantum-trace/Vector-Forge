"""Eligibility policy for alternative relationship evidence."""


def evaluate_visual_relationship_policy(evidence):

    result = {
        "eligible": False,
        "status": "withheld",
        "reason": "insufficient_visual_evidence",
        "evidence_source": None,
    }

    if not isinstance(evidence, dict):
        return result

    status = evidence.get("status")

    if status == "conflicting":

        result["reason"] = "conflicting_visual_evidence"

        return result

    caption = evidence.get("caption_evidence") or {}

    if caption.get("status") != "supported":

        result["reason"] = "caption_not_supportive"

        return result

    spatial = evidence.get("spatial_evidence") or {}

    if spatial.get("status") == "contradicted":

        result["reason"] = "contradictory_geometry"

        return result

    subject = evidence.get("subject_detection") or {}
    target = evidence.get("target_detection") or {}

    if (
        subject.get("confidence", 0) < 0.50
        or target.get("confidence", 0) < 0.50
    ):

        result["reason"] = "incomplete_object_corroboration"

        return result

    if (
        subject.get("detection_id") is None
        or target.get("detection_id") is None
        or subject["detection_id"] == target["detection_id"]
    ):

        result["reason"] = "invalid_instance_assignment"

        return result

    geometry = evidence.get("geometry") or {}

    if not geometry.get("available"):

        result["reason"] = "geometry_unavailable"

        return result

    if geometry.get("iou", 1) >= 0.95:

        result["reason"] = "indistinguishable_instances"

        return result

    if (
        status == "supported"
        and spatial.get("status") == "supported"
    ):

        result.update({
            "eligible": True,
            "status": "visual_supported",
            "reason": "caption_and_geometry_supported",
            "evidence_source": "caption_detection_geometry",
        })

    elif status == "corroborated":

        result.update({
            "eligible": True,
            "status": "visual_corroborated",
            "reason": "caption_and_objects_agree",
            "evidence_source": "caption_and_detection",
        })

    return result
