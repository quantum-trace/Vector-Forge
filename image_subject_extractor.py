"""Extract subject-based discovery queries from image captions."""

from functools import lru_cache


@lru_cache(maxsize=1)
def get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


def extract_subject_queries(caption):

    if not caption or not caption.strip():
        return []

    doc = get_nlp()(caption)

    subjects = [
        token for token in doc
        if token.dep_ == "nsubj"
        and token.pos_ in {"NOUN", "PROPN"}
        and token.head.dep_ == "ROOT"
    ]

    if not subjects:
        subjects = [
            token for token in doc
            if token.dep_ == "ROOT"
            and token.pos_ in {"NOUN", "PROPN"}
        ]

    if not subjects:
        return []

    subject = subjects[0]

    candidates = []

    # Preserve compounds such as "lotus flower".
    compounds = [
        token for token in subject.children
        if token.dep_ == "compound"
    ]

    compound_phrase = " ".join(
        token.text
        for token in sorted(
            compounds + [subject],
            key=lambda token: token.i,
        )
    )

    candidates.append(compound_phrase)

    # Preserve descriptive modifiers.
    modifiers = [
        token for token in subject.children
        if token.dep_ in {"amod", "compound"}
    ]

    descriptive_phrase = " ".join(
        token.text
        for token in sorted(
            modifiers + [subject],
            key=lambda token: token.i,
        )
    )

    candidates.append(descriptive_phrase)

    # Extract subjects represented by another object,
    # such as "a stuffed toy of a pikachu".
    for child in subject.children:

        if child.dep_ == "prep" and child.lower_ == "of":

            for obj in child.children:

                if obj.dep_ == "pobj":

                    parts = [
                        token for token in obj.children
                        if token.dep_ in {"compound", "amod"}
                    ]

                    phrase = " ".join(
                        token.text
                        for token in sorted(
                            parts + [obj],
                            key=lambda token: token.i,
                        )
                    )

                    candidates.insert(0, phrase)

    candidates.append(subject.text)

    results = []
    seen = set()

    for candidate in candidates:

        candidate = candidate.strip()
        key = candidate.casefold()

        if key and key not in seen:
            seen.add(key)
            results.append(candidate)

    return results
