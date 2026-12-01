"""Hybrid geometry and detector-based instance verification."""

from scene_instance_constraints import compare_instances

from scene_detection_matching import (
    geometry_metrics,
    compare_detection_evidence,
)

GEOMETRY_IOU_THRESHOLD = 0.20
GEOMETRY_IOS_THRESHOLD = 0.95


def verify_instances(
    a,
    b,
    requested_name,
    detections=None,
):

    baseline = compare_instances(
        a,
        b,
        requested_name,
    )

    if baseline["status"] in {
        "same_annotation",
        "unconfirmed",
    }:

        return {
            **baseline,
            "ios": None,
            "detector_status": "not_evaluated",
        }

    metrics = geometry_metrics(
        a.get("bbox"),
        b.get("bbox"),
    )

    if metrics is None:

        return {
            "status": "unconfirmed",
            "reason": "invalid_geometry",
            "iou": None,
            "ios": None,
            "detector_status": "not_evaluated",
        }

    suspicious = (
        metrics["iou"] >= GEOMETRY_IOU_THRESHOLD
        or metrics["ios"] >= GEOMETRY_IOS_THRESHOLD
    )

    evidence = None

    detector_status = "unavailable"

    if detections is not None:

        evidence = compare_detection_evidence(
            a,
            b,
            detections,
        )

        detector_status = evidence["status"]

    if detector_status == "duplicate_evidence":

        status = "duplicate_evidence"
        reason = "shared_detector_match"

    elif detector_status == "distinct_evidence":

        status = "distinct_evidence"
        reason = "separate_detector_matches"

    elif suspicious:

        status = "ambiguous"
        reason = "suspicious_geometry"

    else:

        status = "potentially_distinct"
        reason = "low_geometry_overlap"

    return {
        "status": status,
        "reason": reason,
        "iou": metrics["iou"],
        "ios": metrics["ios"],
        "geometry_suspicious": suspicious,
        "detector_status": detector_status,
        "detector_evidence": evidence,
    }
