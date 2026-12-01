"""Controlled compound-object recognition for scene queries."""

from functools import lru_cache

from spacy.matcher import PhraseMatcher
from spacy.symbols import NOUN


COMPOUND_OBJECTS = (
    "teddy bear",
    "hot dog",
    "fire hydrant",
    "traffic light",
    "traffic signal",
    "fire truck",
    "tennis player",
    "tennis racket",
    "baseball player",
    "baseball bat",
    "cell phone",
    "mobile phone",
    "dining table",
    "parking meter",
    "school bus",
    "toilet paper",
    "toilet paper roll",
    "wine glass",
    "coffee table",
    "stop sign",
    "street light",
)


@lru_cache(maxsize=2)
def get_compound_matcher(nlp):

    matcher = PhraseMatcher(
        nlp.vocab,
        attr="LOWER",
    )

    matcher.add(
        "COMPOUND_OBJECT",
        [
            nlp.make_doc(name)
            for name in COMPOUND_OBJECTS
        ],
    )

    return matcher


def parse_with_compounds(nlp, query):

    doc = nlp.make_doc(query)

    matcher = get_compound_matcher(nlp)

    matches = sorted(
        matcher(doc),
        key=lambda item: (
            -(item[2] - item[1]),
            item[1],
        ),
    )

    selected = []
    occupied = set()

    for _, start, end in matches:

        positions = set(range(start, end))

        if occupied.intersection(positions):
            continue

        selected.append(doc[start:end])

        occupied.update(positions)

    if not selected:
        return nlp(doc)

    recognized = {
        span.start_char: span.text.lower()
        for span in selected
    }

    with doc.retokenize() as retokenizer:

        for span in selected:
            retokenizer.merge(span)

    def correct_compound_tags():

        for token in doc:

            if token.idx not in recognized:
                continue

            token.pos = NOUN

            token.tag_ = "NN"

            token.lemma_ = recognized[token.idx]

    # Run the existing pipeline in its original order.
    for name, component in nlp.pipeline:

        if name == "parser":
            correct_compound_tags()

        doc = component(doc)

    # Attribute ruler or lemmatizer may overwrite
    # earlier grammatical corrections.
    correct_compound_tags()

    return doc
