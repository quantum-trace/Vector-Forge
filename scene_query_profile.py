"""Structured query profiling for adaptive relevance fusion."""

from scene_query_parser import parse_scene_query


def profile_query(query):

    parsed = parse_scene_query(query)

    profile = {
        "query": query,
        "parser_status": parsed["status"],
        "parser_reason": parsed.get("reason"),
        "scene_supported": False,
        "object_count": 0,
        "attribute_count": 0,
        "action_count": 0,
        "relationship_count": 0,
        "count_constraint_count": 0,
        "required_instances": 0,
        "constraint_count": 0,
        "complexity": "semantic_only",
        "required_evidence": [],
        "specification": None,
    }

    if parsed["status"] != "parsed":
        return profile

    specification = parsed["specification"]

    objects = specification.get("objects", {})
    relationships = specification.get("relationships", [])
    counts = specification.get("count_constraints", {})

    object_count = len(objects)

    attribute_count = sum(
        len(obj.get("attributes", []))
        for obj in objects.values()
    )

    action_count = sum(
        len(obj.get("actions", []))
        for obj in objects.values()
    )

    relationship_count = len(relationships)

    count_constraint_count = len(counts)

    required_instances = sum(
        counts.get(key, {}).get("minimum", 1)
        for key in objects
    )

    evidence = []

    if object_count:
        evidence.append("object")

    if attribute_count:
        evidence.append("attribute")

    if action_count:
        evidence.append("action")

    if relationship_count:
        evidence.append("relationship")

    if count_constraint_count:
        evidence.append("count")

    constraint_count = (
        object_count
        + attribute_count
        + action_count
        + relationship_count
        + count_constraint_count
    )

    if len(evidence) >= 3 or relationship_count > 1:
        complexity = "compound"

    elif count_constraint_count:
        complexity = "numerical"

    elif relationship_count:
        complexity = "relational"

    elif action_count or attribute_count:
        complexity = "descriptive"

    else:
        complexity = "object_only"

    profile.update({
        "scene_supported": bool(objects),
        "object_count": object_count,
        "attribute_count": attribute_count,
        "action_count": action_count,
        "relationship_count": relationship_count,
        "count_constraint_count": count_constraint_count,
        "required_instances": required_instances,
        "constraint_count": constraint_count,
        "complexity": complexity,
        "required_evidence": evidence,
        "specification": specification,
    })

    return profile
