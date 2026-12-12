"""Query-adaptive, availability-aware relevance fusion."""

import math


WEIGHTS = {
    "semantic_only": (0.40, 0.60, 0.00),
    "object_only":   (0.35, 0.55, 0.10),
    "descriptive":   (0.25, 0.55, 0.20),
    "relational":    (0.20, 0.50, 0.30),
    "numerical":     (0.15, 0.50, 0.35),
    "compound":      (0.15, 0.45, 0.40),
}

DEFAULT_BLIP_THRESHOLD = 0.35

# Conservative text-to-image relevance floor.
DEFAULT_CLIP_FLOOR = 0.25

# Experimental CLIP normalization anchors.
CLIP_LOWER = 0.15
CLIP_UPPER = 0.40


def normalize_clip_similarity(similarity):

    similarity = float(similarity)

    if (
        not math.isfinite(similarity)
        or not -1 <= similarity <= 1
    ):
        raise ValueError("Invalid cosine similarity")

    normalized = (
        (similarity - CLIP_LOWER)
        / (CLIP_UPPER - CLIP_LOWER)
    )

    return max(0.0, min(1.0, normalized))


def fuse_relevance(
    clip_similarity,
    blip_score,
    query_profile,
    scene_evidence=None,
    blip_threshold=DEFAULT_BLIP_THRESHOLD,
):

    blip_score = float(blip_score)
    blip_threshold = float(blip_threshold)

    if (
        not math.isfinite(blip_score)
        or not 0 <= blip_score <= 1
    ):
        raise ValueError("Invalid BLIP score")

    if (
        not math.isfinite(blip_threshold)
        or not 0 <= blip_threshold <= 1
    ):
        raise ValueError("Invalid BLIP threshold")

    clip_score = normalize_clip_similarity(
        clip_similarity
    )

    complexity = query_profile["complexity"]

    alpha, beta, gamma = WEIGHTS[complexity]

    scene_status = "unavailable"
    scene_score = None

    if scene_evidence is not None:

        scene_status = scene_evidence["status"]

        if (
            query_profile["scene_supported"]
            and scene_status == "confirmed"
            and scene_evidence.get("confirmed")
            and scene_evidence.get("scene_score") == 1.0
            and gamma > 0
        ):
            scene_score = 1.0

    semantic_total = alpha + beta

    semantic_score = (
        alpha * clip_score
        + beta * blip_score
    ) / semantic_total

    if scene_score is None:

        gamma = 0.0

    total_weight = alpha + beta + gamma

    effective_weights = {
        "clip": alpha / total_weight,
        "blip": beta / total_weight,
        "scene": gamma / total_weight,
    }

    hybrid_score = (
        effective_weights["clip"] * clip_score
        + effective_weights["blip"] * blip_score
        + effective_weights["scene"]
        * (scene_score or 0.0)
    )

    return {
        "complexity": complexity,
        "clip_similarity": float(clip_similarity),
        "normalized_clip_score": clip_score,
        "blip_score": blip_score,
        "scene_score": scene_score,
        "scene_status": scene_status,
        "semantic_score": semantic_score,
        "hybrid_score": hybrid_score,
        "scene_boost": hybrid_score - semantic_score,
        "effective_weights": effective_weights,
        "blip_threshold": blip_threshold,
        "clip_floor": DEFAULT_CLIP_FLOOR,
        "accepted": (
            blip_score >= blip_threshold
            and clip_similarity >= DEFAULT_CLIP_FLOOR
        ),
        "rejection_reason": (
            "low_clip_similarity"
            if clip_similarity < DEFAULT_CLIP_FLOOR
            else "low_blip_relevance"
            if blip_score < blip_threshold
            else None
        ),
    }
