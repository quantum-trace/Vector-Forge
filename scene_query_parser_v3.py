"""Conservative natural language scene query extraction."""

from functools import lru_cache

import spacy

from scene_compound_objects import parse_with_compounds

from scene_vocabulary import (
    canonical_object,
    canonical_attribute,
    canonical_relation,
)


@lru_cache(maxsize=1)
def get_nlp():

    return spacy.load(
        "en_core_web_sm",
        disable=["ner"],
    )


ACTION_RELATIONS = {
    "wearing": "wearing",
    "wears": "wearing",
    "wear": "wearing",
    "riding": "riding",
    "rides": "riding",
    "ride": "riding",
    "holding": "holding",
    "holds": "holding",
    "hold": "holding",
    "carrying": "carrying",
    "carries": "carrying",
    "carry": "carrying",
    "catching": "catching",
    "catches": "catching",
    "catch": "catching",
}


SPATIAL_RELATIONS = {
    "on",
    "under",
    "underneath",
    "beneath",
    "above",
    "below",
    "in",
    "inside",
    "within",
    "near",
    "beside",
    "behind",
    "atop",
}


ACTION_PREPOSITIONS = {
    ("sitting", "on"): "sitting on",
    ("standing", "on"): "standing on",
    ("lying", "on"): "lying on",
    ("laying", "on"): "lying on",
    ("walking", "on"): "walking on",
    ("walking", "in"): "walking in",
    ("flying", "over"): "flying over",
}


def unsupported(query, reason):

    return {
        "query": query,
        "status": "unsupported",
        "reason": reason,
        "specification": None,
    }


def resolve_subject(verb):

    if verb.dep_ == "acl":

        if verb.head.pos_ == "NOUN":
            return verb.head

    for child in verb.children:

        if child.dep_ == "nsubj":
            return child

    if verb.dep_ == "conj":

        if verb.head.pos_ == "VERB":
            return resolve_subject(verb.head)

    return None


def parse_scene_query(query):

    query = query.strip()

    if not query:
        return unsupported(query, "empty_query")

    doc = parse_with_compounds(
        get_nlp(),
        query,
    )

    # Negation requires separate semantic handling.
    if any(
        token.lower_ in {
            "not", "no", "without", "never",
            "neither", "except", "or",
        }
        or token.dep_ == "neg"
        for token in doc
    ):
        return unsupported(
            query, "negation_or_alternative"
        )

    # Counting constraints will be implemented separately.
    if any(token.pos_ == "NUM" for token in doc):
        return unsupported(
            query, "counting_not_supported"
        )

    objects = {}
    relationships = []
    consumed = set()

    def add_object(token):

        if token.pos_ != "NOUN":
            return None

        # Plural-form names representing a single
        # recognizable object or object category.
        allowed_plural_forms = {
            "headphones",
            "earphones",
            "scissors",
            "glasses",
            "sunglasses",
            "pants",
            "trousers",
            "jeans",
            "shorts",
        }

        if (
            token.tag_ == "NNS"
            and token.lower_ not in allowed_plural_forms
        ):
            return None

        compounds = [
            child for child in token.children
            if child.dep_ == "compound"
        ]

        # Initially support simple noun compounds only.
        if any(
            child.pos_ != "NOUN"
            or child.i >= token.i
            or any(True for _ in child.children)
            for child in compounds
        ):
            return None

        name_tokens = sorted(
            compounds + [token],
            key=lambda item: item.i,
        )

        if compounds:
            object_name = " ".join(
                item.lower_ for item in name_tokens
            )
        elif token.lower_ in allowed_plural_forms:
            object_name = token.lower_
        else:
            object_name = token.lemma_

        # Avoid interpreting post-nominal actions
        # incorrectly tagged as compound nouns.
        if compounds and token.lower_.endswith("ing"):
            return None

        consumed.update(
            child.i for child in compounds
        )

        key = f"obj_{token.i}"

        attributes = []

        for child in token.children:

            if child.dep_ == "amod":
                attributes.append(
                    canonical_attribute(child.lower_)
                )
                consumed.add(child.i)

        objects[key] = {
            "name": canonical_object(object_name),
            "attributes": list(
                dict.fromkeys(attributes)
            ),
        }

        consumed.add(token.i)

        return key

    def add_relationship(subject, predicate, target):

        subject_key = add_object(subject)
        target_key = add_object(target)

        if subject_key is None or target_key is None:
            return False

        relationship = {
            "subject": subject_key,
            "predicate": canonical_relation(predicate),
            "object": target_key,
        }

        if relationship not in relationships:
            relationships.append(relationship)

        return True

    # Direct action relationships and verb-preposition pairs.
    for token in doc:

        if token.pos_ != "VERB":
            continue

        subject = resolve_subject(token)

        if subject is None:
            continue

        action = ACTION_RELATIONS.get(token.lower_)

        if action:

            for child in token.children:

                if child.dep_ == "dobj":

                    if add_relationship(
                        subject, action, child
                    ):
                        consumed.add(token.i)

        for prep in token.children:

            predicate = ACTION_PREPOSITIONS.get(
                (token.lower_, prep.lower_)
            )

            if predicate is None:
                continue

            for target in prep.children:

                if target.dep_ == "pobj":

                    if add_relationship(
                        subject, predicate, target
                    ):
                        consumed.update(
                            [token.i, prep.i]
                        )

    # Direct noun-to-noun spatial relationships.
    for token in doc:

        if token.dep_ != "prep":
            continue

        subject = token.head
        predicate = token.lower_
        relation_tokens = [token.i]

        # Reconstruct "next to".
        if (
            token.lower_ == "to"
            and token.head.lower_ == "next"
        ):
            subject = token.head.head
            predicate = "next to"
            relation_tokens.append(token.head.i)

        elif predicate not in SPATIAL_RELATIONS:
            continue

        if subject.pos_ != "NOUN":
            continue

        for target in token.children:

            if target.dep_ == "pobj":

                if add_relationship(
                    subject, predicate, target
                ):
                    consumed.update(relation_tokens)

    # Simple object-only query.
    if not objects:

        nouns = [
            token for token in doc
            if token.pos_ == "NOUN"
            and token.dep_ != "compound"
        ]

        if len(nouns) == 1:
            add_object(nouns[0])

    if not objects:
        return unsupported(
            query, "no_supported_objects"
        )

    # Do not silently discard meaningful query words.
    remaining = [
        token.text
        for token in doc
        if token.i not in consumed
        and token.pos_ not in {"DET", "PUNCT", "SPACE"}
        and not (
            token.lower_ == "and"
            and token.head.i in consumed
            and len(relationships) > 1
        )
    ]

    if remaining:
        return unsupported(
            query,
            "unhandled_tokens: " + ", ".join(remaining),
        )

    return {
        "query": query,
        "status": "parsed",
        "reason": None,
        "specification": {
            "objects": objects,
            "relationships": relationships,
        },
    }
