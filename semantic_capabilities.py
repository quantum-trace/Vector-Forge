from functools import lru_cache

from semantic_object_classifier import (
    classify_synset,
)

from semantic_synset_reliability import (
    noun_senses,
)

from scene_vocabulary import normalize_text


CAPABILITY_RULES = {
    "potential_interior": {
        "container",
        "enclosed_space",
        "building",
    },

    "travel_surface": {
        "travel_surface",
    },

    "ambiguous_spatial_region": {
        "travel_surface",
        "atmospheric_region",
        "location",
        "liquid",
    },

    "body_part": {
        "body_part",
    },

    "living_organism": {
        "organism",
    },

    "human": {
        "person",
    },

    "vehicle": {
        "vehicle",
    },
}


@lru_cache(maxsize=8192)
def synset_capabilities(synset_name):

    categories = classify_synset(synset_name)

    if categories is None:
        return None

    return frozenset(
        capability
        for capability, required_categories
        in CAPABILITY_RULES.items()
        if categories.intersection(
            required_categories
        )
    )


@lru_cache(maxsize=8192)
def dictionary_semantic_evidence(name):

    name = normalize_text(name)

    senses = sorted(noun_senses(name))

    categories = []
    capabilities = []

    for synset in senses:

        semantic_categories = classify_synset(
            synset
        )

        semantic_capabilities = synset_capabilities(
            synset
        )

        if (
            semantic_categories is None
            or semantic_capabilities is None
        ):
            continue

        categories.append(
            set(semantic_categories)
        )

        capabilities.append(
            set(semantic_capabilities)
        )

    if not categories:

        return {
            "name": name,
            "status": "unknown",
            "synsets": senses,
            "agreed_categories": [],
            "possible_categories": [],
            "agreed_capabilities": [],
            "possible_capabilities": [],
            "source": "wordnet_dictionary",
        }

    agreed_categories = set.intersection(
        *categories
    )

    possible_categories = set.union(
        *categories
    )

    agreed_capabilities = set.intersection(
        *capabilities
    )

    possible_capabilities = set.union(
        *capabilities
    )

    if agreed_categories or agreed_capabilities:

        status = "consensus"

    elif possible_categories or possible_capabilities:

        status = "ambiguous"

    else:

        status = "unclassified"

    return {
        "name": name,
        "status": status,
        "synsets": senses,
        "agreed_categories": sorted(
            agreed_categories
        ),
        "possible_categories": sorted(
            possible_categories
        ),
        "agreed_capabilities": sorted(
            agreed_capabilities
        ),
        "possible_capabilities": sorted(
            possible_capabilities
        ),
        "source": "wordnet_dictionary",
    }
