"""Conservative numerical constraint extraction."""

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

MAX_OBJECT_COUNT = 10


def parse_count_value(text):

    text = text.strip().lower()

    if text in NUMBER_WORDS:
        return NUMBER_WORDS[text]

    if text.isascii() and text.isdigit():

        if len(text) > 2:
            return None

        value = int(text)

        if 1 <= value <= MAX_OBJECT_COUNT:
            return value

    return None


def extract_count_constraints(doc):

    counts = {}
    consumed = set()

    def unsupported(reason):

        return {
            "status": "unsupported",
            "reason": reason,
            "counts": {},
            "consumed": set(),
        }

    for token in doc:

        if token.pos_ != "NUM":
            continue

        value = parse_count_value(token.lower_)

        if value is None:

            return unsupported(
                "unsupported_count_value"
            )

        if (
            token.dep_ != "nummod"
            or token.head.pos_ != "NOUN"
        ):

            return unsupported(
                "unsupported_count_structure"
            )

        noun = token.head

        if noun.i in counts:

            return unsupported(
                "multiple_counts_for_object"
            )

        modifier_indices = set()

        # Recognize the explicit minimum phrase
        # "at least" immediately before the count.

        if (
            token.i >= 2
            and doc[token.i - 2].lower_ == "at"
            and doc[token.i - 1].lower_ == "least"
        ):

            modifier_indices.update([
                token.i - 2,
                token.i - 1,
            ])

        # Reject other numerical modifiers.

        for child in token.children:

            if child.i not in modifier_indices:

                return unsupported(
                    "unsupported_count_modifier"
                )

        if token.i > 0:

            previous = doc[token.i - 1].lower_

            if previous in {
                "exactly", "only", "about",
                "approximately", "around",
                "than", "most", "least",
                "over", "under", "nearly",
                "almost", "roughly",
            } and not modifier_indices:

                return unsupported(
                    "unsupported_count_modifier"
                )

        counts[noun.i] = {
            "minimum": value,
            "mode": "minimum",
            "explicit_minimum": bool(
                modifier_indices
            ),
        }

        consumed.add(token.i)

        consumed.update(modifier_indices)

    return {
        "status": "supported",
        "reason": None,
        "counts": counts,
        "consumed": consumed,
    }
