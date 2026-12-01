"""Query-aware visual object-presence verification."""

import math

from scene_detection_matching import detector_category
from scene_object_detector import get_scene_object_detector


DEFAULT_PRESENCE_CONFIDENCE = 0.50


def extract_requirements(profile):

    if not profile.get("scene_supported"):
        return {}

    specification = profile.get("specification") or {}

    objects = specification.get("objects", {})
    counts = specification.get("count_constraints", {})

    requirements = {}

    for object_id, obj in objects.items():

        category = detector_category(obj["name"])

        minimum = int(
            counts.get(object_id, {}).get("minimum", 1)
        )

        requirements[category] = (
            requirements.get(category, 0) + minimum
        )

    return requirements


def verify_object_presence(
    image,
    profile,
    detector=None,
    confidence=DEFAULT_PRESENCE_CONFIDENCE,
):

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence threshold")

    requirements = extract_requirements(profile)

    result = {
        "status": "not_required",
        "requirements": requirements,
        "supported_requirements": {},
        "unsupported_requirements": {},
        "observed_counts": {},
        "missing_requirements": {},
        "detector_invoked": False,
        "confidence_threshold": confidence,
        "inference_seconds": 0.0,
    }

    if not requirements:
        return result

    try:

        if detector is None:
            detector = get_scene_object_detector()

        for category, minimum in requirements.items():

            destination = (
                "supported_requirements"
                if detector.supports_category(category)
                else "unsupported_requirements"
            )

            result[destination][category] = minimum

        supported = result["supported_requirements"]

        if not supported:

            result["status"] = "unsupported"

            return result

        result["detector_invoked"] = True

        report = detector.detect(
            image,
            confidence=confidence,
        )

        observed = {}

        for detection in report["detections"]:

            category = detection["category"]
            score = float(detection["confidence"])

            if not math.isfinite(score):
                continue

            if score < confidence:
                continue

            observed[category] = (
                observed.get(category, 0) + 1
            )

        missing = {
            category: minimum - observed.get(category, 0)
            for category, minimum in supported.items()
            if observed.get(category, 0) < minimum
        }

        result["observed_counts"] = observed
        result["missing_requirements"] = missing

        result["inference_seconds"] = report.get(
            "inference_seconds", 0.0
        )

        if missing:

            result["status"] = "unconfirmed"

        elif result["unsupported_requirements"]:

            result["status"] = "partially_confirmed"

        else:

            result["status"] = "confirmed"

        return result

    except Exception as exc:

        result["status"] = "failed"
        result["error"] = str(exc)

        return result
