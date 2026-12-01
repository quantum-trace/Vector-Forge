from functools import lru_cache

from nltk.corpus import wordnet as wn

from semantic_synset_reliability import (
    noun_senses,
    inspect_object_synsets,
)


@lru_cache(maxsize=16384)
def hypernym_names(synset_name):

    synset = wn.synset(synset_name)

    return frozenset(
        parent.name()
        for path in synset.hypernym_paths()
        for parent in path
    )


@lru_cache(maxsize=8192)
def direct_parts(synset_name):

    return frozenset(
        part.name()
        for part in wn.synset(
            synset_name
        ).part_meronyms()
    )


@lru_cache(maxsize=8192)
def recursive_parts(synset_name):

    return frozenset(
        part.name()
        for part in wn.synset(
            synset_name
        ).closure(
            lambda item: item.part_meronyms()
        )
    )


@lru_cache(maxsize=32768)
def evaluate_component_pair(subject, target):

    result = {
        "subject": subject,
        "target": target,
        "possible_component": False,
        "evidence": "none",
        "matched_synset": None,
        "matched_whole": None,
    }

    def finish(evidence, part, whole):

        result.update({
            "possible_component": True,
            "evidence": evidence,
            "matched_synset": part,
            "matched_whole": whole,
        })

        return result

    if subject == target:
        return result

    # Level 1: Direct component

    parts = direct_parts(target)

    if subject in parts:

        return finish(
            "direct_part",
            subject,
            target,
        )

    # Level 2: Recursive component

    if subject in recursive_parts(target):

        return finish(
            "recursive_part",
            subject,
            target,
        )

    # Level 3: Specialized direct component

    for part in sorted(parts):

        if subject in hypernym_names(part):

            return finish(
                "specialized_part",
                part,
                target,
            )

    # Level 4: Inherited component

    for parent in sorted(
        hypernym_names(target) - {target}
    ):

        if subject in direct_parts(parent):

            return finish(
                "inherited_part",
                subject,
                parent,
            )

    return result


def inspect_component_relationship(subject, target):

    subject_info = inspect_object_synsets(
        subject
    )

    target_info = inspect_object_synsets(
        target
    )

    subject_reliable = set(
        subject_info["reliable_synsets"]
    )

    target_reliable = set(
        target_info["reliable_synsets"]
    )

    subject_senses = subject_reliable.union(
        noun_senses(subject_info["name"])
    )

    target_senses = target_reliable.union(
        noun_senses(target_info["name"])
    )

    matches = []

    for subject_synset in sorted(subject_senses):

        for target_synset in sorted(target_senses):

            evidence = evaluate_component_pair(
                subject_synset,
                target_synset,
            )

            if not evidence["possible_component"]:
                continue

            match = dict(evidence)

            match["source"] = (
                "compatible_annotations"
                if (
                    subject_synset in subject_reliable
                    and target_synset in target_reliable
                )
                else "alternative_dictionary_sense"
            )

            matches.append(match)

    return {
        "subject": subject_info["name"],
        "target": target_info["name"],
        "possible_component": bool(matches),
        "matches": matches,
        "pairs_examined": (
            len(subject_senses)
            * len(target_senses)
        ),
    }
