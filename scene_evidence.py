"""Availability-aware structured scene evidence extraction."""

from scene_query_profile import profile_query
from scene_constraint_matcher import match_bound_scene


def evaluate_scene_evidence(
    query_profile,
    graph,
    detections=None,
    max_states=10000,
):

    result = {
        "status": "unavailable",
        "scene_score": None,
        "scene_available": graph is not None,
        "query_supported": query_profile["scene_supported"],
        "confirmed": False,
        "binding": None,
        "states_explored": 0,
        "complexity": query_profile["complexity"],
        "required_evidence": query_profile["required_evidence"],
        "matcher_result": None,
    }

    if not query_profile["scene_supported"]:

        result["status"] = "unsupported"

        return result

    if graph is None:

        return result

    matched = match_bound_scene(
        graph,
        query_profile["specification"],
        max_states=max_states,
        detections=detections,
    )

    result.update({
        "status": matched["status"],
        "confirmed": matched["confirmed"],
        "binding": matched.get("binding"),
        "states_explored": matched.get(
            "states_explored", 0
        ),
        "matcher_result": matched,
    })

    # Only confirmed evidence receives a positive score.
    # Missing evidence is not treated as a negative score.

    if matched["confirmed"]:

        result["scene_score"] = 1.0

    return result


def evaluate_query_scene(
    query,
    graph,
    detections=None,
    max_states=10000,
):

    return evaluate_scene_evidence(
        profile_query(query),
        graph,
        detections=detections,
        max_states=max_states,
    )
