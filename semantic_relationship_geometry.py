import math


def normalize_bbox(bbox):

    if not isinstance(bbox, dict):
        return None

    try:

        x = float(bbox["x"])
        y = float(bbox["y"])

        w = float(
            bbox.get("width", bbox.get("w"))
        )

        h = float(
            bbox.get("height", bbox.get("h"))
        )

    except (KeyError, TypeError, ValueError):
        return None

    if not all(
        math.isfinite(v)
        for v in (x, y, w, h)
    ):
        return None

    if w <= 0 or h <= 0:
        return None

    return x, y, w, h


def relationship_geometry(subject_bbox, target_bbox):

    subject = normalize_bbox(subject_bbox)
    target = normalize_bbox(target_bbox)

    if subject is None or target is None:

        return {
            "available": False,
            "reason": "invalid_bbox",
        }

    ax, ay, aw, ah = subject
    bx, by, bw, bh = target

    subject_area = aw * ah
    target_area = bw * bh

    intersection_width = max(
        0.0,
        min(ax + aw, bx + bw) - max(ax, bx)
    )

    intersection_height = max(
        0.0,
        min(ay + ah, by + bh) - max(ay, by)
    )

    intersection = (
        intersection_width * intersection_height
    )

    union = (
        subject_area + target_area - intersection
    )

    subject_cx = ax + aw / 2
    subject_cy = ay + ah / 2

    target_cx = bx + bw / 2
    target_cy = by + bh / 2

    center_inside = (
        bx <= subject_cx <= bx + bw
        and by <= subject_cy <= by + bh
    )

    return {
        "available": True,
        "subject_containment": (
            intersection / subject_area
        ),
        "target_containment": (
            intersection / target_area
        ),
        "iou": intersection / union,
        "subject_target_area_ratio": (
            subject_area / target_area
        ),
        "subject_center_inside_target": (
            center_inside
        ),
        "horizontal_center_offset": (
            (subject_cx - target_cx) / bw
        ),
        "vertical_center_offset": (
            (subject_cy - target_cy) / bh
        ),
    }
