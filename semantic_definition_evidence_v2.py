import re
from functools import lru_cache

from semantic_definition_evidence import (
    inspect_definition,
)


CONTEXTUAL_PATTERNS = {

    "occupant_space": (
        r"\bliving quarters\b",
        r"\bcompartment\b[^.;]{0,100}"
        r"\bwhere\b[^.;]{0,60}"
        r"\b(passengers?|crew|driver|pilot)\b",

        r"\bdesigned to accommodate\b[^.;]{0,60}"
        r"\b(passengers?|crew|people|persons?)\b",

        r"\b(dwelling|living quarters)\b"
        r"[^.;]{0,80}\b(people|crew|family)\b",
    ),

    "passenger_transport": (
        r"\b(vehicle|vessel|aircraft)\b"
        r"[^.;]{0,50}"
        r"\b(carries|carrying|transports|transporting)\b"
        r"[^.;]{0,30}\bpassengers?\b",
    ),

    "storage_space": (
        r"\b(container|receptacle|compartment|space)"
        r"\b[^.;]{0,60}"
        r"\b(for storing|for holding|used to store|"
        r"used for storing|used for storage)\b",

        r"\b(storage compartment|storage chamber)\b",
    ),

    "open_receptacle": (
        r"\bopen container\b",
        r"\b(container|receptacle)\b"
        r"[^.;]{0,50}\bopen at the top\b",
    ),

    "enclosed_space": (
        r"\benclosed (space|area|room|compartment|"
        r"chamber|structure)\b",

        r"\b(space|room|compartment|chamber)\b"
        r"[^.;]{0,40}\benclosed by\b",
    ),

    "enclosed_passage": (
        r"\b(underground|enclosed|covered)"
        r"\s+(passage|passageway|corridor)\b",

        r"\b(passage|passageway)\b"
        r"[^.;]{0,40}\b(through a mountain|"
        r"under the ground)\b",
    ),

    "natural_cavity": (
        r"\b(hollow|cavity)\b"
        r"[^.;]{0,60}\b(earth|rock|mountain|ground)\b",
    ),

    "support_surface": (
        r"\b(flat|horizontal)\s+(surface|platform)\b",
        r"\b(platform|surface)\b"
        r"[^.;]{0,40}\bfor supporting\b",
    ),

    "riding_support": (
        r"\b(ridden|ridden by)\b",
        r"\bstraddl\w*\b",
        r"\bseat\b[^.;]{0,40}\bfor riding\b",
    ),

    "protective_covering": (
        r"\bprotective covering\b",
        r"\bcovering\b[^.;]{0,50}\bto protect\b",
        r"\bcovering\b[^.;]{0,50}\bfrom the sun\b",
    ),

    "mechanical_or_fluid_space": (
        r"\bcontainer of fuel\b",
        r"\b(fuel|gas|oil|water) tank\b",
        r"\bcompartment\b[^.;]{0,40}"
        r"\b(for fuel|for machinery|for an engine)\b",
        r"\bshaft\b[^.;]{0,40}\bwheel rotates\b",
    ),

    "unoccupied_operation": (
        r"\b(unmanned|uncrewed|pilotless)\b",
        r"\bwithout (a )?(pilot|driver|crew)\b",
    ),

    "alternative_configuration": (
        r"\b(platform or cage)\b",
        r"\b(open or enclosed)\b",
        r"\b(with or without)\b",
    ),
}


COMPILED_CONTEXTUAL_PATTERNS = {
    category: tuple(
        re.compile(pattern, re.I)
        for pattern in patterns
    )
    for category, patterns
    in CONTEXTUAL_PATTERNS.items()
}


def extract_contextual_signals(definition):

    if not isinstance(definition, str):
        return {}

    signals = {}

    for category, patterns in (
        COMPILED_CONTEXTUAL_PATTERNS.items()
    ):

        matches = set()

        for pattern in patterns:

            for match in pattern.finditer(definition):

                matches.add(
                    match.group(0).lower()
                )

        if matches:
            signals[category] = sorted(matches)

    return signals


@lru_cache(maxsize=16384)
def _cached_contextual_definition(synset_name):

    original = inspect_definition(synset_name)

    if original["status"] != "available":

        return (
            original["status"],
            "",
            (),
        )

    definition = original["definition"]

    signals = extract_contextual_signals(
        definition
    )

    return (
        "available",
        definition,
        tuple(
            (category, tuple(matches))
            for category, matches
            in sorted(signals.items())
        ),
    )


def inspect_contextual_definition(synset_name):

    if (
        not isinstance(synset_name, str)
        or not synset_name
    ):
        return {
            "synset": synset_name,
            "status": "invalid_synset",
            "definition": "",
            "signals": {},
            "source": "wordnet_contextual_definition",
        }

    status, definition, signals = (
        _cached_contextual_definition(synset_name)
    )

    return {
        "synset": synset_name,
        "status": status,
        "definition": definition,
        "signals": {
            category: list(matches)
            for category, matches in signals
        },
        "source": "wordnet_contextual_definition",
    }
