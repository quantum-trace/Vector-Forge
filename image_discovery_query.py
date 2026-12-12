"""Generate bounded external search variants from image captions."""

import re


STOP_WORDS = frozenset("""
a an the is are was were be being been
this that these those it its his her their
he she they there here
of in on at to for from by with
and or as
image picture photo photograph showing shows
depicts depicting featuring
""".split())


def build_discovery_queries(caption, max_queries=4):
    """Return unique search variants without inventing entities."""

    original = " ".join(str(caption or "").split())

    if not original:
        return []

    words = re.findall(
        r"[\w]+(?:[-'][\w]+)*",
        original.casefold(),
    )

    keywords = [
        word for word in words
        if word not in STOP_WORDS
    ]

    primary_clause = re.split(
        r"\b(?:with|wearing|holding|standing|sitting|lying|parked|sleeping|walking|running|riding)\b",
        original,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    primary_words = [
        word for word in re.findall(
            r"[\w]+(?:[-'][\w]+)*",
            primary_clause.casefold(),
        )
        if word not in STOP_WORDS
    ]

    candidates = [
        original,
        " ".join(primary_words[:5]),
        " ".join(keywords[:6]),
        " ".join(primary_words[:2]),
    ]

    queries = []
    seen = set()

    for candidate in candidates:
        candidate = candidate.strip()
        key = candidate.casefold()

        if not candidate or key in seen:
            continue

        seen.add(key)
        queries.append(candidate)

        if len(queries) >= max(0, int(max_queries)):
            break

    return queries if max_queries > 0 else []
