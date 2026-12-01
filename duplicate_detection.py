"""Exact and near-duplicate image detection."""

import hashlib

import cv2
import imagehash
import numpy as np

from PIL import Image, ImageOps

cv2.setNumThreads(2)

from contextvars import ContextVar
from contextlib import contextmanager

_feature_cache = ContextVar(
    "duplicate_feature_cache",
    default=None,
)


@contextmanager
def feature_cache_scope():
    """Reuse image computations within one grouping operation."""
    token = _feature_cache.set({})

    try:
        yield
    finally:
        _feature_cache.reset(token)


def cached_computation(operation, image, compute):
    cache = _feature_cache.get()

    if cache is None:
        return compute(image)

    key = (operation, id(image))

    if key not in cache:
        cache[key] = (image, compute(image))

    return cache[key][1]



def sha256_hash(image_bytes):
    return hashlib.sha256(image_bytes).hexdigest()


def prepare_image(image):
    return cached_computation(
        "prepare_image",
        image,
        _prepare_image_uncached,
    )


def _prepare_image_uncached(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image.thumbnail((800, 800))
    return image


def perceptual_hash(image):
    return cached_computation(
        "perceptual_hash",
        image,
        _perceptual_hash_uncached,
    )


def _perceptual_hash_uncached(image):
    return imagehash.phash(prepare_image(image))


def perceptual_distance(image_a, image_b):
    return perceptual_hash(image_a) - perceptual_hash(image_b)


def extract_features(image):
    return cached_computation(
        "extract_features",
        image,
        _extract_features_uncached,
    )


def _extract_features_uncached(image):
    image = prepare_image(image)

    gray = cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2GRAY,
    )

    sift = cv2.SIFT_create(nfeatures=1500)

    return sift.detectAndCompute(gray, None)


def geometric_similarity(image_a, image_b):
    kp_a, des_a = extract_features(image_a)
    kp_b, des_b = extract_features(image_b)

    if des_a is None or des_b is None:
        return 0, 0.0

    if len(des_a) < 2 or len(des_b) < 2:
        return 0, 0.0

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    matches = matcher.knnMatch(des_a, des_b, k=2)

    good = []

    for pair in matches:
        if len(pair) == 2:
            m, n = pair

            if m.distance < 0.70 * n.distance:
                good.append(m)

    if len(good) < 12:
        return 0, 0.0

    points_a = np.float32([
        kp_a[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    points_b = np.float32([
        kp_b[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    matrix, mask = cv2.findHomography(
        points_a,
        points_b,
        cv2.RANSAC,
        4.0,
    )

    if matrix is None or mask is None:
        return 0, 0.0

    inliers = int(mask.sum())
    ratio = inliers / len(good)

    return inliers, ratio


def compare_images(image_a, image_b):
    distance = perceptual_distance(image_a, image_b)

    inliers, ratio = geometric_similarity(
        image_a,
        image_b,
    )

    return {
        "phash_distance": distance,
        "geometric_inliers": inliers,
        "geometric_ratio": round(ratio, 4),
    }


def compute_homography(image_a, image_b):
    """Reuse geometric alignment for the same image pair."""

    cache = _feature_cache.get()

    key = (
        "homography",
        id(image_a),
        id(image_b),
    )

    if cache is None:
        return _compute_homography(image_a, image_b)

    if key not in cache:
        cache[key] = _compute_homography(
            image_a, image_b
        )

    return cache[key]


def _compute_homography(image_a, image_b):
    kp_a, des_a = extract_features(image_a)
    kp_b, des_b = extract_features(image_b)

    if des_a is None or des_b is None:
        return None

    if len(des_a) < 2 or len(des_b) < 2:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des_a, des_b, k=2)

    good = [
        pair[0]
        for pair in matches
        if len(pair) == 2
        and pair[0].distance < 0.70 * pair[1].distance
    ]

    if len(good) < 30:
        return None

    points_a = np.float32([
        kp_a[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    points_b = np.float32([
        kp_b[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    matrix, mask = cv2.findHomography(
        points_a, points_b, cv2.RANSAC, 4.0
    )

    if matrix is None or mask is None:
        return None

    inliers = int(mask.sum())
    ratio = inliers / len(good)

    if inliers < 30 or ratio < 0.75:
        return None

    return matrix, inliers, ratio


def crop_coverage(image_a, image_b):
    """Estimate shared image coverage using geometric alignment."""

    a = prepare_image(image_a)
    b = prepare_image(image_b)

    geometry = compute_homography(
        image_a, image_b
    )

    if geometry is None:
        return None

    matrix, inliers, ratio = geometry

    wa, ha = a.size
    wb, hb = b.size

    corners_a = np.float32([
        [0, 0], [wa, 0],
        [wa, ha], [0, ha]
    ]).reshape(-1, 1, 2)

    corners_b = np.float32([
        [0, 0], [wb, 0],
        [wb, hb], [0, hb]
    ]).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(
        corners_a, matrix
    )

    if not np.isfinite(projected).all():
        return None

    if not cv2.isContourConvex(projected):
        return None

    area_a = abs(cv2.contourArea(projected))
    area_b = float(wb * hb)

    if area_a <= 0:
        return None

    overlap, _ = cv2.intersectConvexConvex(
        projected, corners_b
    )

    return {
        "coverage_a": round(
            float(np.clip(overlap / area_a, 0, 1)), 4
        ),
        "coverage_b": round(
            float(np.clip(overlap / area_b, 0, 1)), 4
        ),
        "inliers": inliers,
        "match_ratio": round(ratio, 4),
    }


def classify_images(image_a, image_b):
    """Classify visual redundancy while preserving useful crops."""

    distance = int(perceptual_distance(image_a, image_b))

    # Check exact pixel equality before geometric matching.
    a = ImageOps.exif_transpose(image_a).convert("RGB")
    b = ImageOps.exif_transpose(image_b).convert("RGB")

    if a.size == b.size and a.tobytes() == b.tobytes():
        return {
            "classification": "full_duplicate_candidate",
            "phash_distance": distance,
            "geometry": None,
            "preserve": True,
            "group_candidate": True,
            "exact_pixel_match": True,
        }

    geometry = crop_coverage(image_a, image_b)

    result = {
        "classification": "distinct_or_uncertain",
        "phash_distance": distance,
        "geometry": geometry,
        "preserve": True,
        "group_candidate": False,
    }

    if geometry is None:
        return result

    lower = min(
        geometry["coverage_a"],
        geometry["coverage_b"]
    )

    upper = max(
        geometry["coverage_a"],
        geometry["coverage_b"]
    )

    if upper < 0.98:
        return result

    if lower >= 0.98 and distance <= 4:
        result["classification"] = "full_duplicate_candidate"
        result["group_candidate"] = True

    elif lower >= 0.98:
        return result

    elif lower >= 0.75:
        result["classification"] = "minor_crop"
        result["group_candidate"] = True

    else:
        result["classification"] = "significant_crop"

    return result


def pixel_alignment_similarity(image_a, image_b):
    """Measure pixel agreement after geometric alignment."""

    a = prepare_image(image_a)
    b = prepare_image(image_b)

    geometry = compute_homography(
        image_a, image_b
    )

    if geometry is None:
        return None

    matrix, inliers, ratio = geometry

    array_a = np.asarray(a)
    array_b = np.asarray(b)

    wb, hb = b.size

    aligned = cv2.warpPerspective(
        array_a, matrix, (wb, hb)
    )

    valid = cv2.warpPerspective(
        np.ones(array_a.shape[:2], dtype=np.uint8),
        matrix,
        (wb, hb),
        flags=cv2.INTER_NEAREST
    )

    valid = cv2.erode(
        valid,
        np.ones((5, 5), dtype=np.uint8)
    ).astype(bool)

    if int(valid.sum()) < 100:
        return None

    difference = np.abs(
        aligned.astype(np.float32)
        - array_b.astype(np.float32)
    )

    errors = difference[valid]

    mae = float(errors.mean())

    similarity = 1.0 - mae / 255.0

    return {
        "pixel_similarity": round(similarity, 6),
        "mean_absolute_error": round(mae, 4),
        "valid_pixels": int(valid.sum()),
        "overlap_fraction": round(float(valid.mean()), 4),
        "inliers": inliers,
        "match_ratio": round(ratio, 4),
    }


def decide_duplicate(image_a, image_b, pixel_threshold=0.95):
    """Conservative crop-aware duplicate decision."""

    classification = classify_images(image_a, image_b)

    result = {
        "classification": classification["classification"],
        "action": "preserve_independently",
        "reject_import": False,
        "group_images": False,
        "classification_details": classification,
        "alignment": None,
    }

    if classification.get("exact_pixel_match", False):

        result["action"] = "reject_redundant_import"
        result["reject_import"] = True
        result["group_images"] = True

        return result

    category = classification["classification"]

    if category == "distinct_or_uncertain":
        return result

    alignment = pixel_alignment_similarity(
        image_a, image_b
    )

    result["alignment"] = alignment

    if alignment is None:
        return result

    if alignment["pixel_similarity"] < pixel_threshold:
        return result

    if category == "full_duplicate_candidate":

        result["action"] = "redundant_candidate"
        result["group_images"] = True

    elif category == "minor_crop":

        result["action"] = "preserve_and_group"
        result["group_images"] = True

    elif category == "significant_crop":

        result["action"] = "preserve_independently"

    return result
