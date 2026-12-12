"""Adaptive image-text relevance verification for VectorForge."""

import math
import time

from relevance_engine import RelevanceEngine


def verify_candidates(
    candidates,
    query,
    engine=None,
    target=8,
    max_candidates=40,
    batch_size=2,
    threshold=0.35,
    group_fn=None,
    query_profile=None,
    graph_provider=None,
    detection_provider=None,
    max_scene_states=10000,
    visual_provider=None,
):
    """Verify candidates in their supplied retrieval order."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    for name, value in (
        ("target", target),
        ("max_candidates", max_candidates),
        ("batch_size", batch_size),
    ):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"Invalid {name}")

    threshold = float(threshold)

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")

    if engine is None:
        engine = RelevanceEngine()

    started = time.perf_counter()

    candidates = list(candidates)[:max_candidates]

    accepted = []
    rejected = []
    groups = []

    verified = 0
    cache_hits = 0
    cache_misses = 0
    inference_count = 0
    batches = 0

    visual_checked = 0
    visual_rejected = 0
    visual_errors = 0
    visual_detector_calls = 0

    for start in range(0, len(candidates), batch_size):

        batch = candidates[start:start + batch_size]

        images = [
            candidate["image"]
            for candidate in batch
        ]

        result = engine.score_batch_cached(
            images,
            query,
            batch_size=batch_size,
        )

        scores = result["scores"]

        if len(scores) != len(batch):
            raise RuntimeError("Candidate score count mismatch")

        verified += len(batch)
        cache_hits += result["cache_hits"]
        cache_misses += result["cache_misses"]
        inference_count += result["inference_count"]
        batches += 1

        for candidate, score in zip(batch, scores):

            score = float(score)

            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid candidate score")

            item = {
                key: value
                for key, value in candidate.items()
                if key != "image"
            }

            item["blip_score"] = score
            item["relevance_threshold"] = threshold
            item["accepted"] = score >= threshold

            if item["accepted"] and query_profile is not None:

                from hybrid_candidate_scoring import (
                    score_hybrid_candidate,
                )

                graph = None
                detections = None

                if (
                    query_profile["scene_supported"]
                    and graph_provider is not None
                ):
                    graph = graph_provider(candidate)

                item = score_hybrid_candidate(
                    item,
                    query_profile,
                    graph=graph,
                    detections=None,
                    blip_threshold=threshold,
                    max_states=max_scene_states,
                )

                item["detector_invoked"] = False
                item["detector_status"] = "not_required"

                matcher_result = (
                    item["scene_evidence"].get(
                        "matcher_result"
                    ) or {}
                )

                if (
                    graph is not None
                    and query_profile["count_constraint_count"] > 0
                    and matcher_result.get(
                        "detector_assistance_possible", False
                    )
                ):

                    item["detector_status"] = "unavailable"

                    if detection_provider is not None:

                        item["detector_invoked"] = True

                        try:

                            detections = detection_provider(
                                candidate
                            )

                            if isinstance(detections, dict):
                                detections = detections["detections"]

                            if detections is not None:

                                updated = score_hybrid_candidate(
                                    item,
                                    query_profile,
                                    graph=graph,
                                    detections=detections,
                                    blip_threshold=threshold,
                                    max_states=max_scene_states,
                                )

                                updated["detector_invoked"] = True
                                updated["detector_status"] = "evaluated"

                                item = updated

                            else:

                                item["detector_status"] = "unavailable"

                        except Exception as exc:

                            item["detector_status"] = "failed"
                            item["detector_error"] = str(exc)

            if item["accepted"] and visual_provider is not None:

                visual_checked += 1

                try:

                    visual = visual_provider(candidate)

                    item["visual_verification"] = visual

                    visual_detector_calls += int(
                        visual["detector_invoked"]
                    )

                    if not visual["accepted"]:

                        item["accepted"] = False
                        visual_rejected += 1

                except Exception as exc:

                    visual_errors += 1

                    item["accepted"] = False

                    item["visual_verification"] = {
                        "accepted": False,
                        "status": "verification_failed",
                        "error": str(exc),
                        "detector_invoked": False,
                    }

            if item["accepted"] and query_profile is not None:
                from search_rejection_policy import verify_direction

                direction = verify_direction(
                    engine, candidate["image"], query_profile
                )

                item["direction_verification"] = direction

                if not direction["accepted"]:
                    item["accepted"] = False
                    print("LOCAL RELATIONSHIP REJECTED:",
                          direction, flush=True)

            if item["accepted"]:
                accepted.append(item)
            else:
                rejected.append(item)

        if group_fn is not None:
            groups = group_fn(accepted)
            distinct_count = len(groups)
        else:
            distinct_count = len(accepted)

        if distinct_count >= target:
            break

    if query_profile is not None:

        from hybrid_candidate_scoring import (
            rank_hybrid_candidates,
        )

        if group_fn is not None:

            from hybrid_group_ranking import (
                rank_hybrid_groups,
            )

            groups = rank_hybrid_groups(groups)

        else:

            accepted = rank_hybrid_candidates(
                accepted
            )

    if group_fn is not None:
        selected_groups = groups[:target]
        selected_results = [
            group["representative"]
            for group in selected_groups
        ]
        distinct_count = len(groups)
    else:
        selected_groups = []
        selected_results = accepted[:target]
        distinct_count = len(accepted)

    return {
        "results": selected_results,
        "groups": selected_groups,
        "distinct_accepted": distinct_count,
        "rejected": rejected,
        "requested_results": target,
        "returned_results": len(selected_results),
        "accepted_candidates": len(accepted),
        "candidate_pool": len(candidates),
        "verified_candidates": verified,
        "unverified_candidates": len(candidates) - verified,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "inference_count": inference_count,
        "batches": batches,
        "visual_checked": visual_checked,
        "visual_rejected": visual_rejected,
        "visual_errors": visual_errors,
        "visual_detector_calls": visual_detector_calls,
        "threshold": threshold,
        "target_reached": distinct_count >= target,
        "seconds": time.perf_counter() - started,
    }
