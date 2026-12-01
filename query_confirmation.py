"""Confirmation-first policy for text image searches."""

from copy import deepcopy


def apply_query_confirmation(analysis):

    result = deepcopy(analysis)

    original = result["original_query"]
    normalized = " ".join(original.split())
    effective = result["effective_query"]

    suggestions = []
    seen = {normalized}

    def add_suggestion(text, kind):

        if not isinstance(text, str):
            return

        text = " ".join(text.split())

        if not text or text in seen:
            return

        seen.add(text)

        suggestions.append({
            "query": text,
            "type": kind,
        })

    # Preserve the engine's original decision.
    result["detected_status"] = result["status"]

    # Convert automatic corrections into suggestions.
    if effective != normalized:

        add_suggestion(
            effective,
            result.get("method", "correction"),
        )

    # Preserve spelling, grammar and intent alternatives.
    for item in result.get("suggestions", []):

        add_suggestion(
            item.get("query"),
            item.get("type", "correction"),
        )

    result["suggestions"] = suggestions[:3]

    result["requires_confirmation"] = bool(
        result["suggestions"]
    )

    if result["requires_confirmation"]:

        result["effective_query"] = normalized
        result["status"] = "suggestion"
        result["retrieval_allowed"] = False

    else:

        result["retrieval_allowed"] = bool(normalized)

    return result
