"""Match scene graph annotations to detector evidence."""

from scene_vocabulary import canonical_object
from scene_instance_constraints import valid_bbox

MIN_CONFIDENCE = 0.50
MIN_IOU = 0.30
MIN_IOS = 0.80
MIN_MATCH_MARGIN = 0.10

CATEGORY_MAP = {
    "man": "person",
    "woman": "person",
    "child": "person",
    "boy": "person",
    "girl": "person",
    "puppy": "dog",
    "kitten": "cat",
    "sofa": "couch",
    "airplane": "airplane",
}


def detector_category(name):

    name = canonical_object(name)

    return CATEGORY_MAP.get(name, name)


def geometry_metrics(a, b):

    if not valid_bbox(a) or not valid_bbox(b):
        return None

    intersection = (
        max(
            0,
            min(
                a["x"] + a["width"],
                b["x"] + b["width"],
            ) - max(a["x"], b["x"]),
        )
        *
        max(
            0,
            min(
                a["y"] + a["height"],
                b["y"] + b["height"],
            ) - max(a["y"], b["y"]),
        )
    )

    area_a = a["width"] * a["height"]
    area_b = b["width"] * b["height"]

    return {
        "iou": intersection / (
            area_a + area_b - intersection
        ),
        "ios": intersection / min(area_a, area_b),
    }


def match_annotation(annotation, detections):

    category = detector_category(
        annotation["primary_name"]
    )

    candidates = []

    for detection in detections:

        if detection["category"] != category:
            continue

        if detection["confidence"] < MIN_CONFIDENCE:
            continue

        metrics = geometry_metrics(
            annotation.get("bbox"),
            detection.get("bbox"),
        )

        if metrics is None:
            continue

        if (
            metrics["iou"] < MIN_IOU
            and metrics["ios"] < MIN_IOS
        ):
            continue

        score = (
            0.65 * metrics["iou"]
            + 0.25 * metrics["ios"]
            + 0.10 * detection["confidence"]
        )

        candidates.append({
            "detection_id": detection["detection_id"],
            "category": category,
            "confidence": detection["confidence"],
            "bbox": detection["bbox"],
            "iou": metrics["iou"],
            "ios": metrics["ios"],
            "match_score": score,
        })

    candidates.sort(
        key=lambda d: d["match_score"],
        reverse=True,
    )

    if not candidates:
        return {
            "status": "unmatched",
            "best_match": None,
            "candidates": [],
        }

    if len(candidates) > 1:

        margin = (
            candidates[0]["match_score"]
            - candidates[1]["match_score"]
        )

        if margin < MIN_MATCH_MARGIN:

            return {
                "status": "ambiguous",
                "best_match": None,
                "candidates": candidates,
            }

    return {
        "status": "matched",
        "best_match": candidates[0],
        "candidates": candidates,
    }


def compare_detection_evidence(a, b, detections):

    match_a = match_annotation(a, detections)
    match_b = match_annotation(b, detections)

    result = {
        "annotation_a": match_a,
        "annotation_b": match_b,
    }

    if (
        match_a["status"] != "matched"
        or match_b["status"] != "matched"
    ):

        return {
            **result,
            "status": "uncertain",
            "reason": "insufficient_unique_matches",
        }

    da = match_a["best_match"]
    db = match_b["best_match"]

    if da["detection_id"] == db["detection_id"]:

        return {
            **result,
            "status": "duplicate_evidence",
            "reason": "shared_detection",
        }

    metrics = geometry_metrics(
        da["bbox"],
        db["bbox"],
    )

    if (
        metrics is None
        or metrics["iou"] >= 0.20
        or metrics["ios"] >= 0.95
    ):

        return {
            **result,
            "status": "uncertain",
            "reason": "overlapping_detections",
        }

    return {
        **result,
        "status": "distinct_evidence",
        "reason": "separate_detection_matches",
    }
