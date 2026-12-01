"""Expand minimum-count scene constraints into query nodes."""

from copy import deepcopy

from scene_count_constraints import MAX_OBJECT_COUNT


def expand_count_constraints(specification):

    objects = deepcopy(
        specification.get("objects", {})
    )

    relationships = deepcopy(
        specification.get("relationships", [])
    )

    counts = specification.get(
        "count_constraints", {}
    )

    if len(counts) > 1:
        raise ValueError(
            "Multiple counted objects not supported"
        )

    expanded_objects = {}
    node_mapping = {}
    instance_groups = []

    for query_id, obj in objects.items():

        if query_id not in counts:

            expanded_objects[query_id] = obj
            node_mapping[query_id] = [query_id]

            continue

        constraint = counts[query_id]

        minimum = constraint["minimum"]

        if (
            constraint["mode"] != "minimum"
            or type(minimum) is not int
            or not 1 <= minimum <= MAX_OBJECT_COUNT
        ):

            raise ValueError(
                "Invalid minimum count constraint"
            )

        nodes = []

        for index in range(minimum):

            node_id = (
                f"{query_id}__instance_{index + 1}"
            )

            if (
                node_id in objects
                or node_id in expanded_objects
            ):
                raise ValueError(
                    "Expanded object ID collision"
                )

            expanded_objects[node_id] = deepcopy(obj)

            nodes.append(node_id)

        node_mapping[query_id] = nodes

        instance_groups.append({
            "original_query_id": query_id,
            "name": obj["name"],
            "minimum": minimum,
            "nodes": nodes,
        })

    if any(key not in objects for key in counts):

        raise ValueError(
            "Count references unknown query object"
        )

    expanded_relationships = []

    for relation in relationships:

        subject = relation["subject"]
        target = relation["object"]

        if (
            subject not in node_mapping
            or target not in node_mapping
        ):
            raise ValueError(
                "Unknown relationship endpoint"
            )

        if subject == target and subject in counts:

            raise ValueError(
                "Counted self-relationship unsupported"
            )

        for subject_node in node_mapping[subject]:

            for target_node in node_mapping[target]:

                expanded = deepcopy(relation)

                expanded["subject"] = subject_node
                expanded["object"] = target_node

                expanded_relationships.append(
                    expanded
                )

    return {
        "objects": expanded_objects,
        "relationships": expanded_relationships,
        "instance_groups": instance_groups,
    }
