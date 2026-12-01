"""Wikimedia Commons provider adapter."""

from typing import Any, Callable

from external_sources.base import ImageProvider
from external_sources.normalization import normalize_image_result


class WikimediaProvider(ImageProvider):
    """Adapter around the existing Wikimedia search implementation."""

    def __init__(self, search_function: Callable[..., Any]):
        self.search_function = search_function

    @property
    def name(self) -> str:
        return "wikimedia"

    def search(
        self,
        query: str,
        limit: int = 8,
    ) -> list[dict[str, Any]]:

        query = query.strip()

        if not query:
            return []

        limit = int(limit)

        if limit <= 0:
            return []

        results = self.search_function(query, limit=limit)

        if isinstance(results, dict) and "error" in results:
            raise RuntimeError(
                f"Wikimedia search failed: {results['error']}"
            )

        if not isinstance(results, list):
            raise ValueError("Invalid Wikimedia search response.")

        normalized = []

        for item in results:
            if not isinstance(item, dict):
                continue

            normalized.append(
                normalize_image_result(self.name, item)
            )

        return normalized[:limit]


    def search_page(
        self,
        query: str,
        limit: int = 20,
        continuation=None,
    ) -> dict:

        response = self.search_function(
            query,
            limit=limit,
            continuation=continuation,
            return_page=True,
        )

        if not isinstance(response, dict):
            raise ValueError("Invalid Wikimedia page response.")

        if "error" in response:
            raise RuntimeError(
                f"Wikimedia search failed: {response['error']}"
            )

        results = response.get("results", [])

        if not isinstance(results, list):
            raise ValueError("Invalid Wikimedia page results.")

        return {
            "results": [
                normalize_image_result(self.name, item)
                for item in results
                if isinstance(item, dict)
            ],
            "continuation": response.get("continuation"),
        }
