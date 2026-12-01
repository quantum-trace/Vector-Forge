from functools import lru_cache
from nltk.corpus import wordnet as wn

from semantic_object_resolver import (
    SemanticObjectResolver,
)

from semantic_definition_evidence import (
    inspect_definition,
)


@lru_cache(maxsize=16384)
def affordance_ancestry(synset_name):

    try:
        sense = wn.synset(synset_name)

        return frozenset(
            parent.name()
            for path in sense.hypernym_paths()
            for parent in path
        )

    except Exception:
        return frozenset()


@lru_cache(maxsize=16384)
def direct_interior_parts(synset_name):

    try:
        sense = wn.synset(synset_name)

    except Exception:
        return ()

    matches = []

    for part in sense.part_meronyms():

        roots = affordance_ancestry(part.name())

        if roots.intersection({
            "room.n.01",
            "compartment.n.02",
            "container.n.01",
        }):

            matches.append(part.name())

    return tuple(sorted(matches))


@lru_cache(maxsize=16384)
def _evaluate_sense(synset_name):

    roots = affordance_ancestry(synset_name)

    if not roots:
        return "uncertain", ("invalid_synset",)

    definition = inspect_definition(synset_name)

    signals = set(definition["signals"])

    parts = direct_interior_parts(synset_name)

    evidence = []

    is_vehicle = "vehicle.n.01" in roots

    is_container = "container.n.01" in roots

    is_open_region = bool(
        roots.intersection({
            "way.n.06",
            "atmosphere.n.05",
            "liquid.n.03",
        })
    )

    if is_open_region:

        return (
            "uncertain",
            ("open_region_requires_context",),
        )

    if roots.intersection({
        "room.n.01",
        "building.n.01",
    }):

        return (
            "supported",
            ("established_space_ancestry",),
        )

    # Do not trust inherited container ancestry
    # for vehicles without corroboration.

    if is_vehicle:

        if is_container:
            evidence.append(
                "vehicle_container_inheritance"
            )

        if parts:
            evidence.append(
                "direct_interior_component"
            )

        if "passenger_transport" in signals:
            evidence.append(
                "passenger_transport_definition"
            )

        if "explicit_enclosure" in signals:
            evidence.append(
                "explicit_enclosure_definition"
            )

        if any(item in evidence for item in {
            "direct_interior_component",
            "passenger_transport_definition",
            "explicit_enclosure_definition",
        }):

            return "probable", tuple(evidence)

        return (
            "uncertain",
            tuple(evidence) or (
                "vehicle_interior_not_established",
            ),
        )

    if is_container:

        return (
            "supported",
            ("non_vehicle_container_ancestry",),
        )

    if signals.intersection({
        "explicit_enclosure",
        "container_description",
        "compartment_description",
        "open_top",
        "occupancy_description",
        "shelter_description",
    }):

        return (
            "probable",
            ("definition_requires_corroboration",),
        )

    return (
        "uncertain",
        ("insufficient_affordance_evidence",),
    )


def inspect_sense_affordance(synset_name):

    status, reasons = _evaluate_sense(
        synset_name
    )

    return {
        "synset": synset_name,
        "status": status,
        "reasons": list(reasons),
        "direct_interior_parts": list(
            direct_interior_parts(synset_name)
        ),
        "definition_signals": inspect_definition(
            synset_name
        )["signals"],
    }


class PhysicalAffordanceResolver:

    def __init__(self, visual_domain=None):

        self.semantic_resolver = (
            SemanticObjectResolver(visual_domain)
        )

    def resolve(self, obj):

        semantic = self.semantic_resolver.resolve(
            obj
        )

        result = {
            "name": semantic["name"],
            "status": "uncertain",
            "source": semantic["source"],
            "semantic_status": semantic["status"],
            "sense_evidence": [],
            "reason": "insufficient_reliable_evidence",
        }

        if semantic["status"] != "classified":

            return result

        if semantic["source"] == "compatible_annotations":

            senses = semantic["reliable_synsets"]

        elif semantic["source"] == "dictionary_consensus":

            senses = semantic[
                "dictionary_evidence"
            ]["synsets"]

        else:
            return result

        evidence = [
            inspect_sense_affordance(name)
            for name in senses
        ]

        result["sense_evidence"] = evidence

        if not evidence:
            return result

        statuses = {
            item["status"]
            for item in evidence
        }

        if statuses == {"supported"}:

            result["status"] = "supported"

            result["reason"] = (
                "consistent_containment_affordance"
            )

        elif statuses.issubset({
            "supported",
            "probable",
        }):

            result["status"] = "probable"

            result["reason"] = (
                "containment_requires_corroboration"
            )

        else:

            result["reason"] = (
                "uncertain_or_conflicting_affordance"
            )

        return result
