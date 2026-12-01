"""Openverse image-search provider."""

from typing import Any

import requests

from external_sources.base import ImageProvider
from external_sources.normalization import normalize_image_result


class OpenverseProvider(ImageProvider):
    """Search openly licensed images through the Openverse API."""

    API_URL = "https://api.openverse.org/v1/images/"
    TIMEOUT = 15
    MAX_PAGE_SIZE = 20

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": "VectorForgeImageSearch/1.0"
        })

    @property
    def name(self) -> str:
        return "openverse"

    def search(
        self,
        query: str,
        limit: int = 8,
        page: int = 1,
    ) -> list[dict[str, Any]]:
        """Search Openverse and return normalized image metadata."""

        query = query.strip()
        if not query:
            return []

        limit = int(limit)
        page = int(page)

        if page < 1:
            raise ValueError("Page must be at least 1.")
        if limit <= 0:
            return []

        params = {
            "q": query,
            "page_size": min(limit, self.MAX_PAGE_SIZE),
            "page": page,
        }

        response = self.session.get(
            self.API_URL,
            params=params,
            timeout=self.TIMEOUT,
        )
        response.raise_for_status()

        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Invalid Openverse API response.")

        raw_results = payload.get("results", [])
        if not isinstance(raw_results, list):
            raise ValueError("Openverse results must be a list.")

        normalized = []

        for item in raw_results:
            if not isinstance(item, dict):
                continue

            image_url = item.get("url") or ""
            thumbnail = item.get("thumbnail") or ""

            # An image without a usable image URL cannot be displayed
            # or passed to the external image-ranking pipeline.
            if not image_url:
                continue

            license_code = item.get("license") or "Unknown"
            license_version = item.get("license_version") or ""

            license_label = str(license_code)
            if license_version:
                license_label += f" {license_version}"

            normalized.append(
                normalize_image_result(
                    self.name,
                    {
                        "provider_asset_id": item.get("id"),
                        "source_provider": item.get("provider"),
                        "title": item.get("title"),
                        "thumbnail": thumbnail,
                        "image_url": image_url,
                        "source_url": item.get("foreign_landing_url"),
                        "license": license_label,
                        "license_url": item.get("license_url"),
                        "artist": item.get("creator"),
                        "attribution": item.get("attribution"),
                    },
                )
            )

            if len(normalized) >= limit:
                break

        return normalized
