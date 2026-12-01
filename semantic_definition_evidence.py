import re
from functools import lru_cache
from nltk.corpus import wordnet as wn

from semantic_synset_reliability import (
    noun_senses,
    inspect_object_synsets,
)


DEFINITION_PATTERNS = {
    "explicit_enclosure":
        r"\b(enclosed|enclosure|hollow)\b",

    "container_description":
        r"\b(container|receptacle)\b",

    "compartment_description":
        r"\b(compartment|chamber|cavity)\b",

    "interior_description":
        r"\b(interior|inside|within)\b",

    "occupancy_description":
        r"\b(dwelling|living quarters|accommodat\w*)\b",

    "shelter_description":
        r"\b(shelter|housing)\b",

    "open_top":
        r"\b(open at the top|open container)\b",

    "storage_function":
        r"\b(stor\w*|contain\w*|holding)\b",

    "passenger_transport":
        r"\b(passengers?|crew|freight|cargo)\b",

    "riding_description":
        r"\b(ridden|riding|rider)\b",

    "surface_description":
        r"\b(platform|surface|board|seat)\b",

    "passage_description":
        r"\b(passageway|passage|shaft)\b",

    "structural_boundary":
        r"\b(walls?|ceiling|roof|sides?)\b",

    "alternative_structure":
        r"\b(or|either)\b",
}


COMPILED_PATTERNS = {
    name: re.compile(pattern, re.I)
    for name, pattern in DEFINITION_PATTERNS.items()
}


@lru_cache(maxsize=16384)
def _cached_definition_evidence(synset_name):

    try:
        synset = wn.synset(synset_name)

    except Exception:
        return "invalid_synset", "", ()

    if synset.pos() != wn.NOUN:
        return "non_noun_synset", "", ()

    definition = synset.definition()

    signals = []

    for name, pattern in COMPILED_PATTERNS.items():

        matches = tuple(sorted({
            match.group(0).lower()
            for match in pattern.finditer(definition)
        }))

        if matches:
            signals.append((name, matches))

    return (
        "available",
        definition,
        tuple(signals),
    )


def inspect_definition(synset_name):

    if not isinstance(synset_name, str) or not synset_name:
        return {
            "synset": synset_name,
            "status": "invalid_synset",
            "definition": "",
            "signals": {},
            "source": "wordnet_definition",
        }

    status, definition, signals = (
        _cached_definition_evidence(synset_name)
    )

    return {
        "synset": synset_name,
        "status": status,
        "definition": definition,
        "signals": {
            name: list(matches)
            for name, matches in signals
        },
        "source": "wordnet_definition",
    }


def inspect_object_definitions(obj):

    if not isinstance(obj, dict):
        return {
            "name": "",
            "status": "unknown",
            "reliable_evidence": [],
            "alternative_evidence": [],
            "suspicious_evidence": [],
            "agreed_signals": [],
            "possible_signals": [],
        }

    info = inspect_object_synsets(obj)

    reliable = set(info["reliable_synsets"])
    suspicious = set(info["suspicious_synsets"])

    alternatives = (
        set(noun_senses(info["name"]))
        - reliable
        - suspicious
    )

    reliable_evidence = [
        inspect_definition(name)
        for name in sorted(reliable)
    ]

    alternative_evidence = [
        inspect_definition(name)
        for name in sorted(alternatives)
    ]

    suspicious_evidence = [
        inspect_definition(name)
        for name in sorted(suspicious)
    ]

    available = [
        set(item["signals"])
        for item in reliable_evidence
        if item["status"] == "available"
    ]

    if available:

        agreed = set.intersection(*available)
        possible = set.union(*available)

        if suspicious or agreed != possible:
            status = "ambiguous"
        else:
            status = "available"

    else:
        agreed = set()
        possible = set()
        status = "unresolved"

    return {
        "name": info["name"],
        "status": status,
        "reliable_evidence": reliable_evidence,
        "alternative_evidence": alternative_evidence,
        "suspicious_evidence": suspicious_evidence,
        "agreed_signals": sorted(agreed),
        "possible_signals": sorted(possible),
    }
