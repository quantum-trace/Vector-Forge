"""Combine semantic and structured evidence for candidates."""

import math

from hybrid_relevance import fuse_relevance
from scene_evidence import evaluate_scene_evidence


def score_hybrid_candidate(
    candidate,
    query_profile,
    graph=None,
    detections=None,
    blip_threshold=0.35,
    max_states=10000,
):

    if "clip_similarity" in candidate:

        similarity = float(
            candidate["clip_similarity"]
        )

    elif "distance" in candidate:

        similarity = 1.0 - float(
            candidate["distance"]
        )

    else:

        raise ValueError(
            "Missing CLIP similarity or cosine distance"
        )

    if (
        not math.isfinite(similarity)
        or not -1.000001 <= similarity <= 1.000001
    ):
        raise ValueError("Invalid CLIP similarity")

    similarity = max(-1.0, min(1.0, similarity))

    evidence = evaluate_scene_evidence(
        query_profile,
        graph,
        detections=detections,
        max_states=max_states,
    )

    fusion = fuse_relevance(
        similarity,
        candidate["blip_score"],
        query_profile,
        scene_evidence=evidence,
        blip_threshold=blip_threshold,
    )

    result = {
        key: value
        for key, value in candidate.items()
        if key != "image"
    }

    result.update(fusion)

    result["scene_evidence"] = evidence

    return result


def rank_hybrid_candidates(candidates):

    accepted = [
        candidate
        for candidate in candidates
        if candidate["accepted"]
    ]

    return sorted(
        accepted,
        key=lambda item: (
            -item["hybrid_score"],
            -item["blip_score"],
            -item["clip_similarity"],
        ),
    )
