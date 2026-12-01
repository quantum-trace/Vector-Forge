"""Consistent multi-object scene graph matching."""

from scene_matcher import match_object
from scene_vocabulary import relation_matches


def match_bound_scene(
    graph,
    specification,
    max_states=100000,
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

    for query_id, required in required_objects.items():

        domains[query_id] = [
            object_id
            for object_id, obj in objects.items()
            if match_object(
                obj, required
            )["confirmed"]
        ]

    domain_sizes = {
        key: len(values)
        for key, values in domains.items()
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

    def consistent():

        for relation in required_relations:

            subject = relation["subject"]
            target = relation["object"]

            if (
                subject not in binding
                or target not in binding
            ):
                continue

            observed = edges.get(
                (
                    binding[subject],
                    binding[target],
                ),
                [],
            )

            if not any(
                relation_matches(
                    relation["predicate"],
                    predicate,
                )
                for predicate in observed
            ):
                return False

        return True

    def backtrack(position):

        nonlocal states_explored
        nonlocal budget_exhausted

        if position == len(order):
            return dict(binding)

        query_id = order[position]

        for object_id in domains[query_id]:

            if object_id in used_ids:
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
    }
