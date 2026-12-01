"""Conservative object-instance evidence for numerical queries."""

import math

from scene_vocabulary import object_matches


INSTANCE_OVERLAP_THRESHOLD = 0.85

GROUP_NAMES = {
    "people", "humans", "men", "women",
    "children", "kids", "boys", "girls",
    "dogs", "cats", "puppies", "kittens",
    "cars", "trucks", "buses",
    "birds", "trees", "animals",
    "bicycles", "motorcycles",
    "umbrellas", "elephants",
    "persons", "players",
}

PLURAL_UNIT_EXCEPTIONS = {
    "headphones", "earphones",
    "scissors", "glasses", "sunglasses",
    "pants", "trousers", "jeans", "shorts",
}

GROUP_PREFIXES = (
    "group of ",
    "crowd of ",
    "pair of ",
    "herd of ",
    "flock of ",
    "bunch of ",
)


def is_group_annotation(obj):

    name = obj.get(
        "primary_name", ""
    ).strip().lower()

    if name in PLURAL_UNIT_EXCEPTIONS:
        return False

    if name in GROUP_NAMES:
        return True

    if name.startswith(GROUP_PREFIXES):
        return True

    if name and name[0].isdigit():
        return True

    if name.startswith((
        "two ", "three ", "four ",
        "five ", "six ", "seven ",
        "eight ", "nine ", "ten ",
        "several ", "many ",
    )):
        return True

    return False


def valid_bbox(bbox):

    if not isinstance(bbox, dict):
        return False

    try:

        values = [
            bbox["x"],
            bbox["y"],
            bbox["width"],
            bbox["height"],
        ]

        return (
            all(math.isfinite(v) for v in values)
            and bbox["x"] >= 0
            and bbox["y"] >= 0
            and bbox["width"] > 0
            and bbox["height"] > 0
        )

    except (KeyError, TypeError, ValueError):
        return False


def bbox_iou(a, b):

    if not valid_bbox(a) or not valid_bbox(b):
        return None

    intersection_width = max(
        0,
        min(
            a["x"] + a["width"],
            b["x"] + b["width"],
        ) - max(a["x"], b["x"]),
    )

    intersection_height = max(
        0,
        min(
            a["y"] + a["height"],
            b["y"] + b["height"],
        ) - max(a["y"], b["y"]),
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    union = (
        a["width"] * a["height"]
        + b["width"] * b["height"]
        - intersection
    )

    return intersection / union if union > 0 else None


def compare_instances(
    a,
    b,
    requested_name,
    threshold=INSTANCE_OVERLAP_THRESHOLD,
):

    if not 0 < threshold <= 1:
        raise ValueError("Invalid overlap threshold")

    if (
        a.get("object_id") is None
        or b.get("object_id") is None
    ):
        return {
            "status": "unconfirmed",
            "reason": "missing_object_id",
            "iou": None,
        }

    if a["object_id"] == b["object_id"]:

        return {
            "status": "same_annotation",
            "reason": "identical_object_id",
            "iou": None,
        }

    if not all(
        object_matches(
            requested_name,
            obj.get("primary_name", ""),
        )
        for obj in (a, b)
    ):

        return {
            "status": "unconfirmed",
            "reason": "category_mismatch",
            "iou": None,
        }

    if (
        is_group_annotation(a)
        or is_group_annotation(b)
    ):

        return {
            "status": "unconfirmed",
            "reason": "group_annotation",
            "iou": None,
        }

    overlap = bbox_iou(
        a.get("bbox"),
        b.get("bbox"),
    )

    if overlap is None:

        return {
            "status": "unconfirmed",
            "reason": "invalid_bbox",
            "iou": None,
        }

    if overlap >= threshold:

        return {
            "status": "ambiguous",
            "reason": "high_bbox_overlap",
            "iou": overlap,
        }

    return {
        "status": "potentially_distinct",
        "reason": "below_overlap_threshold",
        "iou": overlap,
    }
