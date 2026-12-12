
"""Shared directional relevance rejection."""

import math

from directional_relationship_verifier import DIRECTIONAL_RELATIONS
from scene_vocabulary import canonical_relation


def competing_relationship_queries(profile):
    spec = profile.get("specification") or {}
    objects = spec.get("objects") or {}
    queries = []

    for relation in spec.get("relationships") or []:
        subject = objects.get(relation.get("subject"), {})
        target = objects.get(relation.get("object"), {})

        first = subject.get("name")
        second = target.get("name")
        predicate = canonical_relation(
            relation.get("predicate", "")
        )

        if not first or not second or first == second:
            continue

        if predicate not in DIRECTIONAL_RELATIONS:
            continue

        queries.append({
            "original": f"{first} {predicate} {second}",
            "competing": f"{second} {predicate} {first}",
        })

    return queries


def verify_direction(engine, image, profile):
    checks = []

    relations = competing_relationship_queries(profile)

    if relations:
        from visual_relationship_adapter import verify_visual_relationship

        evidence = verify_visual_relationship(
            image,
            profile,
        )

        print(
            "INDEPENDENT RELATIONSHIP EVIDENCE:",
            {
                "relationship": evidence.get("relationship"),
                "caption": evidence.get("caption"),
                "eligible": evidence.get("eligible"),
                "status": evidence.get("status"),
                "reason": evidence.get("reason"),
                "caption_evidence": evidence.get("caption_evidence"),
                "error": evidence.get("error"),
            },
            flush=True,
        )

        caption_evidence = evidence.get("caption_evidence") or {}

        if (
            evidence.get("reason") == "conflicting_caption"
            or caption_evidence.get("status") == "conflicting"
        ):
            print(
                "RELATIONSHIP REJECTED: conflicting caption",
                flush=True,
            )

            return {
                "accepted": False,
                "reason": "conflicting_caption",
                "checks": checks,
                "independent_evidence": evidence,
            }

        visual_evidence = evidence.get("visual_evidence") or {}
        spatial_evidence = visual_evidence.get("spatial_evidence") or {}

        if (
            visual_evidence.get("status") == "conflicting"
            or spatial_evidence.get("status") == "contradicted"
        ):
            print(
                "RELATIONSHIP REJECTED: conflicting visual evidence",
                flush=True,
            )

            return {
                "accepted": False,
                "reason": "conflicting_visual_evidence",
                "checks": checks,
                "independent_evidence": evidence,
            }

        if (
            evidence.get("relationship") is not None
            and caption_evidence.get("status") != "supported"
        ):
            reason = (
                "relationship_verification_error"
                if evidence.get("reason") == "visual_verification_error"
                else "insufficient_relationship_evidence"
            )

            print(
                "RELATIONSHIP WITHHELD:", reason,
                flush=True,
            )

            return {
                "accepted": False,
                "reason": reason,
                "checks": checks,
                "independent_evidence": evidence,
            }

    for relation in relations:

        original = float(engine.score_batch_cached(
            [image], relation["original"], batch_size=1
        )["scores"][0])

        competing = float(engine.score_batch_cached(
            [image], relation["competing"], batch_size=1
        )["scores"][0])

        if not all(
            math.isfinite(s) and 0 <= s <= 1
            for s in (original, competing)
        ):
            raise ValueError("Invalid relationship score")

        rejected = (
            competing >= 0.65
            and competing - original >= 0.20
        )

        checks.append({
            **relation,
            "original_score": original,
            "competing_score": competing,
            "rejected": rejected,
        })

        print(
            "DIRECTIONAL CHECK:",
            checks[-1],
            flush=True,
        )

        if rejected:
            return {
                "accepted": False,
                "reason": "reversed_relationship",
                "checks": checks,
            }

    return {
        "accepted": True,
        "reason": "no_strong_reverse_evidence",
        "checks": checks,
    }
