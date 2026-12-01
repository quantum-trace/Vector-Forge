"""Instance-aware structured scene matching for VectorForge."""

from scene_action_matcher import match_object_actions

from scene_vocabulary import (
    object_matches,
    relation_matches,
    attribute_matches,
)


def match_object(obj, specification):

    requested_name = specification["name"]

    primary_match = object_matches(
        requested_name,
        obj.get("primary_name", ""),
    )

    secondary_match = any(
        object_matches(requested_name, name)
        for name in obj.get("secondary_names", [])
    )

    required_attributes = specification.get(
        "attributes", []
    )

    observed_attributes = obj.get(
        "attributes", []
    )

    matched_attributes = []
    unconfirmed_attributes = []

    for requested in required_attributes:

        matched = any(
            attribute_matches(requested, observed)
            for observed in observed_attributes
        )

        if matched:
            matched_attributes.append(requested)
        else:
            unconfirmed_attributes.append(requested)

    action_evidence = match_object_actions(
        obj, specification
    )

    return {
        "object_id": obj["object_id"],
        "primary_name": obj.get("primary_name", ""),
        "action_evidence": action_evidence,
        "matched_actions": action_evidence["matched_actions"],
        "unconfirmed_actions": action_evidence["unconfirmed_actions"],
        "primary_match": primary_match,
        "secondary_match": secondary_match,
        "matched_attributes": matched_attributes,
        "unconfirmed_attributes": unconfirmed_attributes,
        "confirmed": (
            primary_match
            and not unconfirmed_attributes
            and action_evidence["confirmed"]
        ),
    }


def find_matching_objects(graph, specification):

    if graph is None:
        return None

    matches = []

    for obj in graph["objects"]:

        evidence = match_object(
            obj, specification
        )

        if (
            evidence["primary_match"]
            or evidence["secondary_match"]
        ):
            matches.append(evidence)

    return matches


def match_relationship(
    graph,
    subject,
    predicate,
    object_specification,
):

    if graph is None:

        return {
            "status": "unavailable",
            "confirmed": False,
            "matches": [],
            "partial_matches": [],
        }

    objects = {
        obj["object_id"]: obj
        for obj in graph["objects"]
    }

    matches = []
    partial_matches = []

    for rel in graph["relationships"]:

        subject_id = rel["subject_id"]
        object_id = rel["object_id"]

        if (
            subject_id not in objects
            or object_id not in objects
        ):
            continue

        subject_evidence = match_object(
            objects[subject_id],
            subject,
        )

        object_evidence = match_object(
            objects[object_id],
            object_specification,
        )

        subject_possible = (
            subject_evidence["primary_match"]
            or subject_evidence["secondary_match"]
        )

        object_possible = (
            object_evidence["primary_match"]
            or object_evidence["secondary_match"]
        )

        if not (
            subject_possible and object_possible
        ):
            continue

        predicate_match = relation_matches(
            predicate,
            rel["predicate"],
        )

        confirmed = (
            subject_evidence["confirmed"]
            and object_evidence["confirmed"]
            and predicate_match
        )

        evidence = {
            "relationship_id": rel.get(
                "relationship_id"
            ),
            "subject_id": subject_id,
            "object_id": object_id,
            "observed_predicate": rel["predicate"],
            "predicate_match": predicate_match,
            "subject_evidence": subject_evidence,
            "object_evidence": object_evidence,
            "confirmed": confirmed,
        }

        if confirmed:
            matches.append(evidence)
        else:
            partial_matches.append(evidence)

    return {
        "status": (
            "confirmed"
            if matches
            else "unconfirmed"
        ),
        "confirmed": bool(matches),
        "matches": matches,
        "partial_matches": partial_matches,
    }


def match_scene(graph, specification):

    if graph is None:

        return {
            "status": "unavailable",
            "confirmed": False,
            "object_evidence": [],
            "relationship_evidence": [],
        }

    object_evidence = []

    for required in specification.get(
        "objects", []
    ):

        candidates = find_matching_objects(
            graph, required
        )

        object_evidence.append({
            "required": required,
            "confirmed": any(
                item["confirmed"]
                for item in candidates
            ),
            "candidates": candidates,
        })

    relationship_evidence = []

    for required in specification.get(
        "relationships", []
    ):

        evidence = match_relationship(
            graph,
            required["subject"],
            required["predicate"],
            required["object"],
        )

        relationship_evidence.append({
            "required": required,
            **evidence,
        })

    requirements = (
        object_evidence
        + relationship_evidence
    )

    confirmed = bool(requirements) and all(
        item["confirmed"]
        for item in requirements
    )

    return {
        "status": (
            "confirmed"
            if confirmed
            else "unconfirmed"
        ),
        "confirmed": confirmed,
        "object_evidence": object_evidence,
        "relationship_evidence": relationship_evidence,
        "total_requirements": len(requirements),
        "confirmed_requirements": sum(
            item["confirmed"]
            for item in requirements
        ),
    }
