from functools import lru_cache

from scene_vocabulary import canonical_relation

from semantic_relationship_evidence import (
    evaluate_predicate,
)


ACTION_FAMILIES = {
    "carrying": "transporting_object",
    "holding": "grasping_object",
    "riding": "riding_support",
    "wearing": "wearing_object",
    "pulling": "pulling_object",
    "pushing": "pushing_object",
    "supporting": "supporting_object",
    "sitting on": "surface_contact",
    "standing on": "surface_contact",
    "lying on": "surface_contact",
    "walking on": "surface_contact",
    "resting on": "surface_contact",
    "perched on": "surface_contact",
    "sleeping on": "surface_contact",
    "on": "surface_contact",
}


ACTION_ENTAILMENTS = {
    "riding": frozenset({"on"}),
    "sitting on": frozenset({"on"}),
    "standing on": frozenset({"on"}),
    "lying on": frozenset({"on"}),
    "walking on": frozenset({"on"}),
    "resting on": frozenset({"on"}),
    "perched on": frozenset({"on"}),
    "sleeping on": frozenset({"on"}),
}


@lru_cache(maxsize=8192)
def _evaluate_action(
    requested,
    observed,
    reversed_direction,
):

    req = canonical_relation(requested)
    obs = canonical_relation(observed)

    base = evaluate_predicate(
        requested,
        observed,
        reversed_direction=reversed_direction,
    )

    req_family = ACTION_FAMILIES.get(req)
    obs_family = ACTION_FAMILIES.get(obs)

    if not req_family and not obs_family:

        return (
            base["status"],
            base["confirmed"],
            base["reason"],
            req_family,
            obs_family,
        )

    # Never infer directional action equivalence
    # from a reversed relationship.

    if reversed_direction:

        return (
            "uncertain",
            False,
            "reverse_action_evidence",
            req_family,
            obs_family,
        )

    if req == obs:

        return (
            "confirmed",
            True,
            "exact_forward_action",
            req_family,
            obs_family,
        )

    # Directional entailment:
    # riding can support "on", but "on"
    # cannot independently establish riding.

    if req in ACTION_ENTAILMENTS.get(
        obs, frozenset()
    ):

        return (
            "confirmed",
            True,
            "compatible_action_entailment",
            req_family,
            obs_family,
        )

    if req_family and obs_family:

        return (
            "uncertain",
            False,
            "distinct_action_relationships",
            req_family,
            obs_family,
        )

    return (
        base["status"],
        base["confirmed"],
        base["reason"],
        req_family,
        obs_family,
    )


def evaluate_action_relationship(
    requested,
    observed,
    reversed_direction=False,
):

    if not isinstance(requested, str):
        requested = ""

    if not isinstance(observed, str):
        observed = ""

    status, confirmed, reason, req_family, obs_family = (
        _evaluate_action(
            requested,
            observed,
            bool(reversed_direction),
        )
    )

    return {
        "requested": requested,
        "observed": observed,
        "reversed_direction": bool(
            reversed_direction
        ),
        "status": status,
        "confirmed": confirmed,
        "reason": reason,
        "requested_family": req_family,
        "observed_family": obs_family,
    }
