from functools import lru_cache

import spacy


@lru_cache(maxsize=1)
def get_nlp():
    return spacy.load("en_core_web_sm")


DIRECT_ACTIONS = {
    "ride": "riding",
    "rid": "riding",
    "hold": "holding",
    "carry": "carrying",
    "wear": "wearing",
    "chase": "chasing",
    "pull": "pulling",
    "push": "pushing",
    "catch": "catching",
    "eat": "eating",
}


SPATIAL_RELATIONS = {
    "on": "on",
    "under": "under",
    "beneath": "under",
    "above": "above",
    "below": "below",
    "behind": "behind",
    "beside": "beside",
    "near": "near",
    "inside": "inside",
    "in": "inside",
}


POSTURE_ACTIONS = {
    "sit": "sitting",
    "stand": "standing",
    "lie": "lying",
    "lay": "lying",
    "rest": "resting",
    "perch": "perched",
    "sleep": "sleeping",
    "walk": "walking",
}


OBJECT_ALIASES = {
    "sofa": "couch",
}


def object_name(token):

    if token.pos_ != "NOUN":
        return None

    if any(
        child.dep_ == "poss"
        for child in token.children
    ):
        return None

    compounds = sorted(
        [
            child for child in token.children
            if child.dep_ == "compound"
        ] + [token],
        key=lambda item: item.i,
    )

    name = " ".join(
        item.lemma_.lower()
        for item in compounds
    )

    return OBJECT_ALIASES.get(name, name)


def get_subject(token):

    subjects = [
        child for child in token.children
        if child.dep_ == "nsubj"
        and child.pos_ == "NOUN"
    ]

    if len(subjects) == 1:
        return subjects[0]

    if token.dep_ == "acl":
        if token.head.pos_ == "NOUN":
            return token.head

    if token.dep_ == "advcl":

        markers = {
            child.lower_
            for child in token.children
            if child.dep_ == "mark"
        }

        if markers == {"while"}:
            if not any(
                child.dep_ in {"nsubj", "nsubjpass"}
                for child in token.children
            ):
                return get_subject(token.head)

    return None


def uncertain_sentence(sentence):

    blocked = {
        "not", "never", "no", "without",
        "maybe", "perhaps", "possibly",
        "might", "could", "would", "may",
        "if", "or", "seem", "appear",
        "pretend", "imagine", "want",
        "picture", "painting", "drawing",
        "poster", "illustration",
    }

    return any(
        token.dep_ == "neg"
        or token.lower_ in blocked
        or token.lemma_.lower() in blocked
        for token in sentence
    )


def extract_relationships(caption):

    doc = get_nlp()(caption)

    relationships = []
    seen = set()

    def add(subject, predicate, target):

        if subject is None or target is None:
            return

        subject_name = object_name(subject)
        target_name = object_name(target)

        if not subject_name or not target_name:
            return

        if subject.i == target.i:
            return

        key = (
            subject.i,
            predicate,
            target.i,
        )

        if key in seen:
            return

        seen.add(key)

        relationships.append({
            "subject": subject_name,
            "predicate": predicate,
            "object": target_name,
            "subject_id": subject.i,
            "object_id": target.i,
        })

    for sentence in doc.sents:

        if uncertain_sentence(sentence):
            continue

        for token in sentence:

            lemma = token.lemma_.lower()

            if token.lower_ == "riding":
                lemma = "ride"

            if token.pos_ not in {"VERB", "AUX"}:
                continue

            subject = get_subject(token)

            if subject is None:
                continue

            if lemma in DIRECT_ACTIONS:

                for child in token.children:

                    if child.dep_ == "dobj":

                        add(
                            subject,
                            DIRECT_ACTIONS[lemma],
                            child,
                        )

            if (
                lemma not in POSTURE_ACTIONS
                and lemma != "be"
            ):
                continue

            for prep in token.children:

                if prep.dep_ != "prep":
                    continue

                relation = SPATIAL_RELATIONS.get(
                    prep.lower_
                )

                if relation is None:
                    continue

                for target in prep.children:

                    if target.dep_ != "pobj":
                        continue

                    actual_target = target

                    # Handle "on top of a couch".
                    if (
                        relation == "on"
                        and target.lower_ == "top"
                    ):

                        candidates = [
                            obj
                            for child in target.children
                            if child.lower_ == "of"
                            for obj in child.children
                            if obj.dep_ == "pobj"
                        ]

                        if len(candidates) != 1:
                            continue

                        actual_target = candidates[0]

                    predicate = relation

                    if (
                        lemma in POSTURE_ACTIONS
                        and relation in {"on", "under"}
                    ):
                        predicate = (
                            POSTURE_ACTIONS[lemma]
                            + " "
                            + relation
                        )

                    add(
                        subject,
                        predicate,
                        actual_target,
                    )

    return relationships
