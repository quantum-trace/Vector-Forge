from collections import deque
from functools import lru_cache

from nltk.corpus import wordnet as wn

from semantic_definition_evidence_v2 import (
    inspect_contextual_definition,
)


PHYSICAL_SIGNALS = frozenset({
    "occupant_space",
    "storage_space",
    "enclosed_space",
    "open_receptacle",
    "enclosed_passage",
    "mechanical_or_fluid_space",
})


@lru_cache(maxsize=16384)
def _cached_component_evidence(synset_name):

    try:
        sense = wn.synset(synset_name)

    except Exception:
        return "invalid_synset", ()

    if sense.pos() != wn.NOUN:
        return "non_noun_synset", ()

    queue = deque([(sense, 0)])

    visited = set()
    records = []

    while queue:

        current, depth = queue.popleft()

        if current.name() in visited:
            continue

        visited.add(current.name())

        for part in current.part_meronyms():

            evidence = inspect_contextual_definition(
                part.name()
            )

            signals = frozenset(
                evidence["signals"]
            ).intersection(PHYSICAL_SIGNALS)

            if not signals:
                continue

            records.append((
                part.name(),
                current.name(),
                depth,
                tuple(sorted(signals)),
            ))

        for parent in (
            current.hypernyms()
            + current.instance_hypernyms()
        ):

            queue.append((parent, depth + 1))

    records = tuple(sorted(
        set(records),
        key=lambda item: (
            item[2],
            item[1],
            item[0],
        ),
    ))

    return "available", records


def inspect_physical_components(synset_name):

    result = {
        "synset": synset_name,
        "status": "invalid_synset",
        "direct_evidence": [],
        "inherited_evidence": [],
        "direct_capabilities": [],
        "inherited_capabilities": [],
        "source": "wordnet_physical_components",
    }

    if (
        not isinstance(synset_name, str)
        or not synset_name
    ):
        return result

    status, records = _cached_component_evidence(
        synset_name
    )

    result["status"] = status

    direct_capabilities = set()
    inherited_capabilities = set()

    for part, owner, depth, signals in records:

        record = {
            "component": part,
            "owner": owner,
            "inheritance_depth": depth,
            "signals": list(signals),
            "strength": (
                "direct"
                if depth == 0
                else "inherited"
            ),
        }

        if depth == 0:

            result["direct_evidence"].append(
                record
            )

            direct_capabilities.update(signals)

        else:

            result["inherited_evidence"].append(
                record
            )

            inherited_capabilities.update(signals)

    result["direct_capabilities"] = sorted(
        direct_capabilities
    )

    result["inherited_capabilities"] = sorted(
        inherited_capabilities
    )

    return result
