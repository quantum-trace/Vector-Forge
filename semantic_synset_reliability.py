from functools import lru_cache

from nltk.corpus import wordnet as wn

from scene_vocabulary import normalize_text


@lru_cache(maxsize=16384)
def noun_forms(name):

    name = normalize_text(name).replace(" ", "_")

    if not name:
        return frozenset()

    forms = {name}

    base = wn.morphy(name, wn.NOUN)

    if base:
        forms.add(base)

    return frozenset(forms)


@lru_cache(maxsize=16384)
def noun_senses(name):

    name = normalize_text(name).replace(" ", "_")

    return frozenset(
        synset.name()
        for synset in wn.synsets(
            name,
            pos=wn.NOUN,
        )
    )


@lru_cache(maxsize=16384)
def check_synset_reliability(name, synset_name):

    name = normalize_text(name)

    if not name:

        return "missing_name"

    try:

        synset = wn.synset(synset_name)

    except Exception:

        return "invalid_synset"

    if synset.pos() != wn.NOUN:

        return "non_noun_synset"

    lemmas = {
        lemma.name().lower()
        for lemma in synset.lemmas()
    }

    if noun_forms(name).intersection(lemmas):

        return "direct_lemma_match"

    if synset_name in noun_senses(name):

        return "dictionary_sense_match"

    tokens = name.split()

    if len(tokens) > 1:

        phrase_senses = noun_senses(name)

        if phrase_senses:

            ancestor_matches = []

            for sense_name in phrase_senses:

                sense = wn.synset(sense_name)

                ancestors = {
                    parent.name()
                    for path in sense.hypernym_paths()
                    for parent in path
                }

                ancestor_matches.append(
                    synset_name in ancestors
                )

            if all(ancestor_matches):

                return "phrase_ancestor_match"

            if any(ancestor_matches):

                return "ambiguous_phrase_ancestor"

            return "lexical_mismatch"

        head = tokens[-1]

        if (
            noun_forms(head).intersection(lemmas)
            or synset_name in noun_senses(head)
        ):

            return "compound_head_match"

    return "lexical_mismatch"


def inspect_object_synsets(obj):

    name = obj.get("primary_name", "")

    if not name:

        names = obj.get("names") or []

        if names:
            name = names[0]

    synsets = obj.get("synsets") or []

    if isinstance(synsets, str):
        synsets = [synsets]

    reliable = []
    suspicious = []
    details = []

    for synset in dict.fromkeys(synsets):

        status = check_synset_reliability(
            name,
            synset,
        )

        details.append({
            "synset": synset,
            "status": status,
        })

        if status in {
            "direct_lemma_match",
            "dictionary_sense_match",
        }:

            reliable.append(synset)

        else:

            suspicious.append(synset)

    return {
        "name": name,
        "reliable_synsets": reliable,
        "suspicious_synsets": suspicious,
        "details": details,
    }
