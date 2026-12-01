"""Consistent multi-object scene graph matching."""

from scene_matcher import match_object
from functools import lru_cache

from contextual_relationship_verifier_v5 import (
    ContextualRelationshipVerifier,
)


@lru_cache(maxsize=1)
def get_contextual_verifier():
    return ContextualRelationshipVerifier()


from scene_count_expansion import expand_count_constraints

from scene_instance_constraints import (
    is_group_annotation,
    valid_bbox,
)


from scene_hybrid_instances import verify_instances


def match_bound_scene(
    graph,
    specification,
    max_states=100000,
    detections=None,
):

    if graph is None:
        return {
            "status": "unavailable",
            "confirmed": False,
            "binding": None,
            "states_explored": 0,
        }

    if max_states < 1:
        raise ValueError("max_states must be positive")

    specification = expand_count_constraints(
        specification
    )

    instance_groups = specification.get(
        "instance_groups", []
    )

    counted_nodes = {
        node
        for group in instance_groups
        for node in group["nodes"]
    }

    required_objects = specification.get(
        "objects", {}
    )

    required_relations = specification.get(
        "relationships", []
    )

    if not required_objects:
        return {
            "status": "unconfirmed",
            "confirmed": False,
            "binding": None,
            "states_explored": 0,
        }

    for relation in required_relations:

        if (
            relation["subject"] not in required_objects
            or relation["object"] not in required_objects
        ):
            raise ValueError(
                "Relationship references unknown query object"
            )

    objects = {
        obj["object_id"]: obj
        for obj in graph["objects"]
    }

    # Build candidate domains for each query object.

    domains = {}
    domain_cache = {}

    for query_id, required in required_objects.items():

        cache_key = (
            required["name"],
            tuple(sorted(required.get("attributes", []))),
            tuple(sorted(required.get("actions", []))),
            query_id in counted_nodes,
        )

        if cache_key in domain_cache:

            domains[query_id] = domain_cache[cache_key]

            continue

        domains[query_id] = [
            object_id
            for object_id, obj in objects.items()
            if match_object(
                obj, required
            )["confirmed"]
            and (
                query_id not in counted_nodes
                or (
                    not is_group_annotation(obj)
                    and valid_bbox(obj.get("bbox"))
                )
            )
        ]

        if query_id in counted_nodes:

            domains[query_id].sort()

        domain_cache[cache_key] = domains[query_id]

    domain_sizes = {
        key: len(values)
        for key, values in domains.items()
    }

    # Early cardinality pruning.
    for group in instance_groups:

        available_ids = {
            object_id
            for node in group["nodes"]
            for object_id in domains[node]
        }

        if len(available_ids) < group["minimum"]:

            return {
                "status": "unconfirmed",
                "confirmed": False,
                "binding": None,
                "domain_sizes": domain_sizes,
                "states_explored": 0,
                "budget_exhausted": False,
                "instance_groups": instance_groups,
                "instance_comparisons": 0,
                "pruning_reason": "insufficient_candidates",
            }

    if any(not values for values in domains.values()):

        return {
            "status": "unconfirmed",
            "confirmed": False,
            "binding": None,
            "domain_sizes": domain_sizes,
            "states_explored": 0,
        }

    # Index observed directed relationships.

    edges = {}

    for relation in graph["relationships"]:

        key = (
            relation["subject_id"],
            relation["object_id"],
        )

        edges.setdefault(key, []).append(
            relation["predicate"]
        )

    # Minimum remaining values heuristic:
    # Process the smallest candidate domain first.

    order = sorted(
        domains,
        key=lambda key: len(domains[key])
    )

    binding = {}
    used_ids = set()

    states_explored = 0
    budget_exhausted = False

    instance_comparison_cache = {}

    counted_node_lookup = {
        node: (group, index)
        for group in instance_groups
        for index, node in enumerate(group["nodes"])
    }

    symmetry_pruned = 0

    def candidate_order_valid(query_id, object_id):

        entry = counted_node_lookup.get(query_id)

        if entry is None:
            return True

        group, index = entry

        nodes = group["nodes"]

        for other_index, node in enumerate(nodes):

            if node not in binding:
                continue

            other_id = binding[node]

            if other_index < index and other_id >= object_id:
                return False

            if other_index > index and other_id <= object_id:
                return False

        remaining_before = sum(
            node not in binding
            for node in nodes[:index]
        )

        remaining_after = sum(
            node not in binding
            for node in nodes[index + 1:]
        )

        available_before = sum(
            candidate < object_id
            and candidate not in used_ids
            for candidate in domains[query_id]
        )

        available_after = sum(
            candidate > object_id
            and candidate not in used_ids
            for candidate in domains[query_id]
        )

        if available_before < remaining_before:
            return False

        if available_after < remaining_after:
            return False

        return True

    def symmetry_consistent():

        for group in instance_groups:

            assigned = [
                binding[node]
                for node in group["nodes"]
                if node in binding
            ]

            if any(
                a >= b
                for a, b in zip(
                    assigned,
                    assigned[1:],
                )
            ):
                return False

        return True

    def instances_consistent():

        for group in instance_groups:

            assigned = [
                binding[node]
                for node in group["nodes"]
                if node in binding
            ]

            for i in range(len(assigned)):

                for j in range(i + 1, len(assigned)):

                    a = assigned[i]
                    b = assigned[j]

                    cache_key = (
                        group["name"],
                        min(a, b),
                        max(a, b),
                    )

                    if cache_key not in instance_comparison_cache:

                        instance_comparison_cache[cache_key] = (
                            verify_instances(
                                objects[a],
                                objects[b],
                                group["name"],
                                detections=detections,
                            )
                        )

                    result = instance_comparison_cache[
                        cache_key
                    ]

                    if result["status"] not in {
                        "potentially_distinct",
                        "distinct_evidence",
                    }:

                        return False

        return True

    relationship_cache = {}

    def relationship_confirmed(
        requested,
        subject_id,
        target_id,
    ):

        key = (
            requested,
            subject_id,
            target_id,
        )

        if key in relationship_cache:
            return relationship_cache[key]

        verifier = get_contextual_verifier()

        subject = objects[subject_id]
        target = objects[target_id]

        for reverse in (False, True):

            edge_key = (
                (target_id, subject_id)
                if reverse
                else (subject_id, target_id)
            )

            for observed in edges.get(edge_key, []):

                evidence = verifier.verify(
                    requested,
                    observed,
                    subject,
                    target,
                    reversed_direction=reverse,
                )

                if evidence["confirmed"]:

                    relationship_cache[key] = True

                    return True

        relationship_cache[key] = False

        return False

    def consistent():

        if not symmetry_consistent():
            return False

        if not instances_consistent():
            return False

        for relation in required_relations:

            subject = relation["subject"]
            target = relation["object"]

            if (
                subject not in binding
                or target not in binding
            ):
                continue

            if not relationship_confirmed(
                relation["predicate"],
                binding[subject],
                binding[target],
            ):
                return False

        return True

    def backtrack(position):

        nonlocal states_explored
        nonlocal budget_exhausted
        nonlocal symmetry_pruned

        if position == len(order):
            return dict(binding)

        query_id = order[position]

        for object_id in domains[query_id]:

            if object_id in used_ids:
                continue

            if not candidate_order_valid(
                query_id,
                object_id,
            ):

                symmetry_pruned += 1

                continue

            if states_explored >= max_states:

                budget_exhausted = True
                return None

            states_explored += 1

            binding[query_id] = object_id
            used_ids.add(object_id)

            if consistent():

                result = backtrack(position + 1)

                if result is not None:
                    return result

            used_ids.remove(object_id)
            del binding[query_id]

            if budget_exhausted:
                return None

        return None

    result = backtrack(0)

    instance_status_counts = {}

    for evidence in instance_comparison_cache.values():

        evidence_status = evidence["status"]

        instance_status_counts[evidence_status] = (
            instance_status_counts.get(
                evidence_status, 0
            ) + 1
        )

    ambiguous_pairs = [
        {
            "category": category,
            "object_id_a": object_id_a,
            "object_id_b": object_id_b,
            "iou": evidence.get("iou"),
            "ios": evidence.get("ios"),
        }
        for (
            category,
            object_id_a,
            object_id_b,
        ), evidence in instance_comparison_cache.items()
        if evidence["status"] == "ambiguous"
    ]

    detector_assistance_possible = (
        result is None
        and not budget_exhausted
        and detections is None
        and bool(ambiguous_pairs)
    )

    if result is not None:
        status = "confirmed"

    elif budget_exhausted:
        status = "budget_exhausted"

    else:
        status = "unconfirmed"

    return {
        "status": status,
        "confirmed": result is not None,
        "binding": result,
        "domain_sizes": domain_sizes,
        "states_explored": states_explored,
        "budget_exhausted": budget_exhausted,
        "instance_groups": instance_groups,
        "instance_comparisons": len(
            instance_comparison_cache
        ),
        "symmetry_pruned": symmetry_pruned,
        "instance_status_counts": instance_status_counts,
        "ambiguous_instance_pairs": ambiguous_pairs,
        "detector_assistance_possible": (
            detector_assistance_possible
        ),
    }
