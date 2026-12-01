"""Orchestrate searches across multiple external image providers."""

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from external_sources.normalization import normalize_image_result


# Parameters commonly used only to resize or transform an image.
# Keep other parameters because some URLs use them for authentication.
_RESIZE_PARAMETERS = {
    "width", "height", "w", "h", "fit",
    "quality", "q", "auto", "format",
}


def _canonical_image_url(url: str) -> str:
    """Create a comparison key without common resizing parameters."""

    parts = urlsplit(url.strip())

    remaining_params = [
        (key, value)
        for key, value in parse_qsl(
            parts.query,
            keep_blank_values=True,
        )
        if key.casefold() not in _RESIZE_PARAMETERS
    ]

    return urlunsplit((
        parts.scheme.casefold(),
        parts.netloc.casefold(),
        parts.path.rstrip("/"),
        urlencode(remaining_params),
        "",
    ))


def search_external_images(
    query: str,
    providers: list,
    limit: int = 8,
) -> dict:
    """
    Search multiple providers and merge their results.

    A provider failure is recorded without preventing other providers
    from returning results.

    Results are interleaved in provider order to avoid allowing one
    provider to dominate the merged result list.
    """

    query = str(query or "").strip()
    limit = int(limit)

    report = {
        "results": [],
        "provider_errors": {},
    }

    if not query or limit <= 0:
        return report

    provider_results = []

    for provider in providers:
        provider_name = getattr(provider, "name", None) or type(provider).__name__

        try:
            raw_results = provider.search(query, limit=limit)

            if not isinstance(raw_results, list):
                raise ValueError(
                    "Provider must return a list of image results."
                )

            normalized_results = []

            for item in raw_results:
                normalized_results.append(
                    normalize_image_result(provider_name, item)
                )

            provider_results.append(normalized_results)

        except Exception as exc:
            report["provider_errors"][provider_name] = str(exc)

    # Round-robin merge: one result per provider per round.
    seen_urls = set()
    position = 0

    while len(report["results"]) < limit:
        found_result = False

        for results in provider_results:
            if position >= len(results):
                continue

            found_result = True
            item = results[position]

            canonical_url = _canonical_image_url(item["image_url"])

            if canonical_url in seen_urls:
                continue

            seen_urls.add(canonical_url)
            report["results"].append(item)

            if len(report["results"]) >= limit:
                break

        if not found_result:
            break

        position += 1

    return report
