from functools import lru_cache

from nltk.corpus import wordnet as wn


SEMANTIC_ROOTS = {
    "container": {
        "container.n.01",
    },
    "enclosed_space": {
        "room.n.01",
    },
    "building": {
        "building.n.01",
    },
    "vehicle": {
        "vehicle.n.01",
    },
    "travel_surface": {
        "way.n.06",
    },
    "location": {
        "location.n.01",
    },
    "atmospheric_region": {
        "atmosphere.n.05",
    },
    "liquid": {
        "liquid.n.03",
    },
    "body_part": {
        "body_part.n.01",
    },
    "organism": {
        "organism.n.01",
    },
    "person": {
        "person.n.01",
    },
}


@lru_cache(maxsize=8192)
def classify_synset(synset_name):

    try:

        synset = wn.synset(synset_name)

        ancestors = {
            parent.name()
            for path in synset.hypernym_paths()
            for parent in path
        }

    except Exception:

        return None

    categories = {
        category
        for category, roots in SEMANTIC_ROOTS.items()
        if ancestors.intersection(roots)
    }

    return frozenset(categories)


def classify_object(obj):

    if not isinstance(obj, dict):

        return {
            "status": "unknown",
            "categories": [],
            "possible_categories": [],
            "source": "none",
        }

    synsets = obj.get("synsets") or []

    if isinstance(synsets, str):
        synsets = [synsets]

    classifications = []
    valid_synsets = []
    invalid_synsets = []

    for name in dict.fromkeys(synsets):

        categories = classify_synset(name)

        if categories is None:

            invalid_synsets.append(name)
            continue

        classifications.append(set(categories))
        valid_synsets.append(name)

    if not classifications:

        return {
            "status": "unknown",
            "categories": [],
            "possible_categories": [],
            "source": "none",
            "valid_synsets": [],
            "invalid_synsets": invalid_synsets,
        }

    agreed = set.intersection(*classifications)
    possible = set.union(*classifications)

    if invalid_synsets or agreed != possible:

        status = "ambiguous"

    elif agreed:

        status = "classified"

    else:

        status = "unclassified"

    return {
        "status": status,
        "categories": sorted(agreed),
        "possible_categories": sorted(possible),
        "source": "annotated_synsets",
        "valid_synsets": valid_synsets,
        "invalid_synsets": invalid_synsets,
    }
