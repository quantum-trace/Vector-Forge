"""Conservative natural language scene query extraction."""

from functools import lru_cache

import spacy

from scene_compound_objects import parse_with_compounds

from scene_count_constraints import extract_count_constraints

from scene_action_vocabulary import canonical_action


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

    # Extract supported minimum-count constraints.
    count_result = extract_count_constraints(doc)

    if count_result["status"] == "unsupported":
        return unsupported(
            query,
            count_result["reason"],
        )

    counts = count_result["counts"]

    # Initially support only one explicitly counted
    # object category per query.
    if len(counts) > 1:
        return unsupported(
            query,
            "multiple_counted_objects_not_supported",
        )

    objects = {}
    relationships = []
    consumed = set(count_result["consumed"])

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
            and token.i not in counts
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

            if (
                child.dep_ == "amod"
                and canonical_action(child.lower_) is None
            ):
                attributes.append(
                    canonical_attribute(child.lower_)
                )
                consumed.add(child.i)

        existing = objects.get(key, {})

        objects[key] = {
            "name": canonical_object(object_name),
            "attributes": list(
                dict.fromkeys(attributes)
            ),
        }

        if existing.get("actions"):
            objects[key]["actions"] = list(
                existing["actions"]
            )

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


    # Standalone actions attached to specific objects.
    for token in doc:

        action = canonical_action(token.lower_)

        if action is None or token.i in consumed:
            continue

        subject = None

        if token.pos_ in {"VERB", "ADJ"}:
            subject = resolve_subject(token)

        # Prenominal actions: "sleeping cat".
        if (
            subject is None
            and token.dep_ in {"amod", "acl"}
            and token.head.pos_ == "NOUN"
        ):
            subject = token.head

        # Recover post-nominal actions incorrectly
        # classified as root nouns by spaCy.
        if (
            subject is None
            and token.pos_ == "NOUN"
            and token.dep_ == "ROOT"
            and token.lower_.endswith("ing")
        ):

            candidates = [
                child for child in token.children
                if child.dep_ == "compound"
                and child.pos_ == "NOUN"
                and child.i == token.i - 1
                and canonical_action(child.lower_) is None
            ]

            if len(candidates) == 1:

                candidate = candidates[0]

                allowed_dependencies = {
                    "det",
                    "amod",
                    "nummod",
                    "compound",
                    "punct",
                }

                if all(
                    child.dep_ in allowed_dependencies
                    for child in candidate.children
                ):
                    subject = candidate

        # Conservative fallback for short image queries
        # whose action was incorrectly tagged as a noun.
        if subject is None:

            meaningful = [
                item for item in doc
                if item.pos_ not in {
                    "DET", "PUNCT", "SPACE"
                }
            ]

            if len(meaningful) == 2:

                other = next(
                    (
                        item for item in meaningful
                        if item.i != token.i
                    ),
                    None,
                )

                if (
                    other is not None
                    and other.pos_ == "NOUN"
                    and canonical_action(other.lower_) is None
                ):
                    subject = other

        if subject is None:
            continue

        # Do not discard action targets or modifiers.
        if any(
            child.dep_ in {
                "dobj", "obj", "prep",
                "advmod", "neg", "prt",
            }
            for child in token.children
        ):
            continue

        key = add_object(subject)

        if key is None:
            continue

        actions = objects[key].setdefault(
            "actions", []
        )

        if action not in actions:
            actions.append(action)

        consumed.add(token.i)

        for child in token.children:

            if (
                child.dep_ == "aux"
                and child.lemma_ == "be"
            ):
                consumed.add(child.i)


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

    specification = {
        "objects": objects,
        "relationships": relationships,
    }

    if counts:

        count_constraints = {}

        for token_id, constraint in counts.items():

            key = f"obj_{token_id}"

            if key not in objects:
                return unsupported(
                    query,
                    "unresolved_counted_object",
                )

            count_constraints[key] = constraint

        specification["count_constraints"] = (
            count_constraints
        )

    return {
        "query": query,
        "status": "parsed",
        "reason": None,
        "specification": specification,
    }
