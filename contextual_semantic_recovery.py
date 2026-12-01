from functools import lru_cache

from semantic_synset_reliability import (
    noun_senses,
)


COLOR_MODIFIERS = frozenset({
    "black", "white", "red", "green",
    "blue", "yellow", "brown", "orange",
    "pink", "purple", "gray", "grey",
    "beige", "silver", "gold",
})


@lru_cache(maxsize=8192)
def recover_descriptive_sense(name, synsets):

    words = name.lower().strip().split()

    if len(words) < 2:
        return None

    # Preserve known complete dictionary phrases.
    if noun_senses(name):
        return None

    if words[0] not in COLOR_MODIFIERS:
        return None

    base_name = " ".join(words[1:])

    candidates = set(noun_senses(base_name))

    if not candidates:
        return None

    # Do not select an arbitrary dictionary sense
    # or discard conflicting annotations.

    if not synsets:
        return None

    if not set(synsets).issubset(candidates):
        return None

    return base_name, tuple(sorted(set(synsets)))


def recover_semantic_object(obj):

    name = obj.get("primary_name", "")

    if not isinstance(name, str):
        return obj, None

    synsets = obj.get("synsets") or []

    if isinstance(synsets, str):
        synsets = [synsets]

    if not all(isinstance(s, str) for s in synsets):
        return obj, None

    recovered = recover_descriptive_sense(
        name,
        tuple(sorted(set(synsets))),
    )

    if recovered is None:
        return obj, None

    base_name, senses = recovered

    normalized = dict(obj)

    normalized["primary_name"] = base_name
    normalized["synsets"] = list(senses)

    evidence = {
        "original_name": name,
        "semantic_base_name": base_name,
        "synsets": list(senses),
        "source": "descriptive_modifier_recovery",
        "strength": "provisional",
    }

    return normalized, evidence
