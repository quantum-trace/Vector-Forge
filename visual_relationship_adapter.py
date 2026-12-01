"""Query-aware alternative visual relationship verification."""

from visual_caption_cache import (
    get_visual_caption_cache,
)

from scene_object_detector import (
    get_scene_object_detector,
)

from combined_relationship_evidence import (
    evaluate_combined_evidence,
)

from visual_relationship_policy import (
    evaluate_visual_relationship_policy,
)


def extract_simple_relationship(profile):

    if not profile.get("scene_supported"):
        return None

    if profile.get("relationship_count") != 1:
        return None

    if profile.get("complexity") != "relational":
        return None

    for key in (
        "attribute_count",
        "action_count",
        "count_constraint_count",
    ):

        if profile.get(key, 0) != 0:
            return None

    specification = profile.get("specification") or {}

    objects = specification.get("objects") or {}

    relationships = (
        specification.get("relationships") or []
    )

    if len(objects) != 2 or len(relationships) != 1:
        return None

    if specification.get("count_constraints"):
        return None

    relationship = relationships[0]

    subject_id = relationship.get("subject")
    target_id = relationship.get("object")

    if subject_id == target_id:
        return None

    subject = objects.get(subject_id)
    target = objects.get(target_id)

    if not subject or not target:
        return None

    for item in (subject, target):

        if item.get("attributes") or item.get("actions"):
            return None

        if not item.get("name"):
            return None

    predicate = relationship.get("predicate")

    if not predicate:
        return None

    return {
        "subject": subject["name"],
        "predicate": predicate,
        "target": target["name"],
    }


def verify_visual_relationship(
    image,
    profile,
    caption_cache=None,
    detector=None,
):

    result = {
        "eligible": False,
        "status": "withheld",
        "reason": "unsupported_visual_query",
        "evidence_source": None,
        "relationship": None,
        "caption": None,
        "caption_cache_hit": None,
        "detector_invoked": False,
        "visual_evidence": None,
    }

    relationship = extract_simple_relationship(
        profile
    )

    if relationship is None:
        return result

    result["relationship"] = relationship

    try:

        if caption_cache is None:
            caption_cache = get_visual_caption_cache()

        caption_result = caption_cache.get_caption(
            image
        )

        caption = caption_result["caption"]

        result["caption"] = caption

        result["caption_cache_hit"] = (
            caption_result["cache_hit"]
        )

        from caption_visual_evidence import (
            evaluate_caption_evidence,
        )

        caption_evidence = evaluate_caption_evidence(
            relationship["subject"],
            relationship["predicate"],
            relationship["target"],
            caption,
        )

        result["caption_evidence"] = caption_evidence

        # Avoid unnecessary object detection when
        # the caption does not support the relationship.

        if caption_evidence["status"] != "supported":

            result["reason"] = (
                "conflicting_caption"
                if caption_evidence["status"] == "conflicting"
                else "caption_not_supportive"
            )

            return result

        if detector is None:
            detector = get_scene_object_detector()

        result["detector_invoked"] = True

        detections = detector.detect(
            image,
            confidence=0.50,
        )

        evidence = evaluate_combined_evidence(
            relationship["subject"],
            relationship["predicate"],
            relationship["target"],
            caption,
            detections,
            confidence_threshold=0.50,
        )

        result["visual_evidence"] = evidence

        policy = evaluate_visual_relationship_policy(
            evidence
        )

        result.update(policy)

        return result

    except Exception as error:

        result["eligible"] = False
        result["status"] = "withheld"
        result["reason"] = "visual_verification_error"
        result["error"] = str(error)

        return result
