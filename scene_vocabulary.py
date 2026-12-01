"""Controlled semantic vocabulary for VectorForge scene matching."""

from scene_graph_engine import normalize_text


OBJECT_ALIASES = {
    "puppy": {"puppy", "puppies"},
    "kitten": {"kitten", "kittens"},
    "dog": {
        "dog", "dogs", "domestic dog",
        "canine",
    },
    "cat": {
        "cat", "cats", "domestic cat",

    },
    "sofa": {
        "sofa", "sofas", "couch", "couches",
    },
    "person": {
        "person", "people", "human", "humans",
    },
    "man": {
        "man", "men", "male person",
    },
    "woman": {
        "woman", "women", "female person",
    },
    "child": {
        "child", "children", "kid", "kids",
    },
    "bicycle": {
        "bicycle", "bicycles", "cycle",
        "pedal bike",
    },
    "motorcycle": {
        "motorcycle", "motorcycles",
        "motorbike", "motorbikes",
    },
    "car": {
        "car", "cars", "automobile",
        "automobiles",
    },
    "airplane": {
        "airplane", "airplanes",
        "aeroplane", "aircraft plane",
    },
    "headphones": {
        "headphones", "headphone",
        "earphone", "earphones",
    },
    "tree": {
        "tree", "trees",
    },
    "bird": {
        "bird", "birds",
    },
    "fish": {
        "fish", "fishes",
    },
    "building": {
        "building", "buildings",
    },
}


RELATION_ALIASES = {
    "on": {
        "on", "on top of", "atop",
    },
    "under": {
        "under", "underneath", "beneath",
    },
    "above": {
        "above", "higher than",
    },
    "below": {
        "below", "lower than",
    },
    "inside": {
        "inside", "in", "within",
    },
    "next to": {
        "next to", "beside", "adjacent to",
    },
    "near": {
        "near", "close to", "nearby",
    },
    "behind": {
        "behind", "in back of",
    },
    "in front of": {
        "in front of",
    },
    "sitting on": {
        "sitting on", "seated on", "sits on",
    },
    "standing on": {
        "standing on", "stands on",
    },
    "lying on": {
        "lying on", "laying on", "lies on",
    },
    "holding": {
        "holding", "holds",
    },
    "wearing": {
        "wearing", "wears",
    },
    "riding": {
        "riding", "rides",
    },
    "carrying": {
        "carrying", "carries",
    },
    "catching": {
        "catching", "catches",
    },
    "flying over": {
        "flying over", "flies over",
    },
    "walking on": {
        "walking on", "walks on",
    },
    "walking in": {
        "walking in", "walks in",
    },
}


ATTRIBUTE_ALIASES = {
    "gray": {"gray", "grey"},
    "large": {"large", "big"},
    "small": {"small", "little"},
    "wooden": {"wooden", "made of wood"},
    "lying": {"lying", "laying"},
}


def build_lookup(groups):

    lookup = {}

    for canonical, aliases in groups.items():

        for alias in aliases | {canonical}:

            alias = normalize_text(alias)

            if (
                alias in lookup
                and lookup[alias] != canonical
            ):
                raise ValueError(
                    f"Ambiguous alias: {alias}"
                )

            lookup[alias] = canonical

    return lookup


OBJECT_LOOKUP = build_lookup(OBJECT_ALIASES)
RELATION_LOOKUP = build_lookup(RELATION_ALIASES)
ATTRIBUTE_LOOKUP = build_lookup(ATTRIBUTE_ALIASES)


def canonical_object(value):

    value = normalize_text(value)

    return OBJECT_LOOKUP.get(value, value)


def canonical_relation(value):

    value = normalize_text(value)

    return RELATION_LOOKUP.get(value, value)


def canonical_attribute(value):

    value = normalize_text(value)

    return ATTRIBUTE_LOOKUP.get(value, value)


# Directional category matching:
# a man satisfies "person", but "person"
# does not necessarily satisfy "man".

OBJECT_PARENTS = {
    "puppy": {"dog"},
    "kitten": {"cat"},
    "man": {"person"},
    "woman": {"person"},
    "child": {"person"},
}


# Specific relationships can satisfy broader
# queries, but not necessarily the reverse.

RELATION_PARENTS = {
    "sitting on": {"on"},
    "standing on": {"on"},
    "lying on": {"on"},
    "walking on": {"on"},
    "walking in": {"inside"},

    # Additional caption-derived relationships.
    "resting on": {"on"},
    "perched on": {"on"},
    "sleeping on": {"on"},

    "sitting under": {"under"},
    "standing under": {"under"},
    "lying under": {"under"},
    "resting under": {"under"},
    "sleeping under": {"under"},
    "walking under": {"under"},
    "perched under": {"under"},
}


def object_matches(requested, observed):

    requested = canonical_object(requested)
    observed = canonical_object(observed)

    if not requested or not observed:
        return False

    return (
        requested == observed
        or requested in OBJECT_PARENTS.get(
            observed, set()
        )
    )


def relation_matches(requested, observed):

    requested = canonical_relation(requested)
    observed = canonical_relation(observed)

    if not requested or not observed:
        return False

    return (
        requested == observed
        or requested in RELATION_PARENTS.get(
            observed, set()
        )
    )


def attribute_matches(requested, observed):

    requested = canonical_attribute(requested)
    observed = canonical_attribute(observed)

    return bool(
        requested
        and observed
        and requested == observed
    )
