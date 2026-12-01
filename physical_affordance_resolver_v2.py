from functools import lru_cache

from physical_affordance_resolver import affordance_ancestry
from semantic_definition_evidence_v2 import inspect_contextual_definition
from physical_component_evidence import inspect_physical_components
from semantic_object_resolver import SemanticObjectResolver


CONTAINMENT_CAPABILITIES = frozenset({
    "occupant_space",
    "enclosed_space",
    "storage_space",
    "open_receptacle",
    "enclosed_passage",
    "natural_cavity",
    "general_containment",
})


SENSE_CAPABILITIES = {
    "car.n.01": ("occupant_space",),
    "bus.n.01": ("occupant_space",),
    "train.n.01": ("occupant_space",),
    "airplane.n.01": ("occupant_space",),
    "helicopter.n.01": ("occupant_space",),
    "ship.n.01": ("occupant_space",),
    "submarine.n.01": ("occupant_space",),
    "houseboat.n.01": ("occupant_space",),
    "tent.n.01": ("occupant_space",),
    "cave.n.01": ("natural_cavity",),
    "tunnel.n.01": ("enclosed_passage",),
    "corridor.n.01": ("enclosed_passage",),
    "bowl.n.01": ("open_receptacle",),
    "basket.n.01": ("open_receptacle",),
    "cup.n.01": ("open_receptacle",),
    "cabinet.n.01": ("storage_space",),
    "refrigerator.n.01": ("storage_space",),
    "drawer.n.01": ("storage_space",),
}


@lru_cache(maxsize=16384)
def _evaluate_sense(synset_name):

    roots = affordance_ancestry(synset_name)

    if not roots:
        return "uncertain", (), (), ("invalid_synset",)

    definition = inspect_contextual_definition(synset_name)

    if definition["status"] != "available":
        return "uncertain", (), (), (definition["status"],)

    components = inspect_physical_components(synset_name)

    signals = set(definition["signals"])
    direct = set(components["direct_capabilities"])
    inherited = set(components["inherited_capabilities"])

    supported = set()
    probable = set()
    reasons = []

    if roots.intersection({
        "room.n.01",
        "building.n.01",
    }):
        supported.add("enclosed_space")
        reasons.append("established_space_ancestry")

    curated = SENSE_CAPABILITIES.get(synset_name, ())

    if curated:
        probable.update(curated)
        reasons.append("curated_sense_capability")

    contextual = signals.intersection(
        CONTAINMENT_CAPABILITIES
    )

    if contextual:
        probable.update(contextual)
        reasons.append("contextual_definition_evidence")

    transport = bool(roots.intersection({
        "vehicle.n.01",
        "public_transport.n.01",
        "craft.n.02",
    }))

    if "container.n.01" in roots and not transport:
        probable.add("general_containment")
        reasons.append("container_ancestry_candidate")

    if direct.intersection(CONTAINMENT_CAPABILITIES):
        reasons.append("direct_component_corroboration")

    if inherited.intersection(CONTAINMENT_CAPABILITIES):
        reasons.append("inherited_component_evidence_only")

    conflicts = signals.intersection({
        "unoccupied_operation",
        "riding_support",
        "protective_covering",
        "alternative_configuration",
        "support_surface",
        "mechanical_or_fluid_space",
    })

    if conflicts:
        reasons.extend(
            "context_warning:" + signal
            for signal in sorted(conflicts)
        )

        if supported or probable:
            return (
                "uncertain",
                (),
                tuple(sorted(supported | probable)),
                tuple(reasons),
            )

    open_region = bool(roots.intersection({
        "way.n.06",
        "atmosphere.n.05",
        "liquid.n.03",
        "location.n.01",
    }))

    if open_region:
        if (
            "enclosed_passage" not in (supported | probable)
            and not supported
        ):
            return (
                "uncertain",
                (),
                tuple(sorted(probable)),
                tuple(reasons + [
                    "open_region_requires_context"
                ]),
            )

    probable -= supported

    if supported:
        status = "supported"
    elif probable:
        status = "probable"
    else:
        status = "uncertain"

    return (
        status,
        tuple(sorted(supported)),
        tuple(sorted(probable)),
        tuple(reasons or [
            "insufficient_affordance_evidence"
        ]),
    )


def inspect_sense_affordance_v2(synset_name):

    if not isinstance(synset_name, str) or not synset_name:
        return {
            "synset": synset_name,
            "status": "uncertain",
            "supported_capabilities": [],
            "probable_capabilities": [],
            "reasons": ["invalid_synset"],
        }

    status, supported, probable, reasons = (
        _evaluate_sense(synset_name)
    )

    return {
        "synset": synset_name,
        "status": status,
        "supported_capabilities": list(supported),
        "probable_capabilities": list(probable),
        "reasons": list(reasons),
    }


class PhysicalAffordanceResolverV2:

    def __init__(self, visual_domain=None):
        self.semantic_resolver = SemanticObjectResolver(
            visual_domain
        )

    def resolve(self, obj):

        semantic = self.semantic_resolver.resolve(obj)

        result = {
            "name": semantic["name"],
            "status": "uncertain",
            "source": semantic["source"],
            "semantic_status": semantic["status"],
            "supported_capabilities": [],
            "probable_capabilities": [],
            "possible_capabilities": [],
            "sense_evidence": [],
            "reason": "insufficient_reliable_evidence",
        }

        reliable = semantic["reliable_synsets"]
        suspicious = semantic["suspicious_synsets"]

        if suspicious:
            result["reason"] = "suspicious_annotation_evidence"
            return result

        if reliable:
            senses = reliable
            result["source"] = "compatible_annotations"
        else:
            senses = semantic["dictionary_evidence"]["synsets"]

            if senses:
                result["source"] = (
                    "dictionary_affordance_consensus"
                )

        evidence = [
            inspect_sense_affordance_v2(name)
            for name in senses
        ]

        result["sense_evidence"] = evidence

        if not evidence:
            return result

        supported_sets = [
            set(item["supported_capabilities"])
            for item in evidence
        ]

        possible_sets = [
            set(item["supported_capabilities"])
            | set(item["probable_capabilities"])
            for item in evidence
        ]

        result["possible_capabilities"] = sorted(
            set.union(*possible_sets)
        )

        if any(
            item["status"] == "uncertain"
            for item in evidence
        ):
            result["reason"] = (
                "uncertain_or_conflicting_senses"
            )
            return result

        agreed_supported = set.intersection(
            *supported_sets
        )

        agreed_possible = set.intersection(
            *possible_sets
        )

        result["supported_capabilities"] = sorted(
            agreed_supported
        )

        result["probable_capabilities"] = sorted(
            agreed_possible - agreed_supported
        )

        if agreed_supported:
            result["status"] = "supported"
            result["reason"] = (
                "consistent_supported_capability"
            )

        elif agreed_possible:
            result["status"] = "probable"
            result["reason"] = (
                "consistent_probable_capability"
            )

        else:
            result["reason"] = (
                "no_shared_physical_capability"
            )

        return result
