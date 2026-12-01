"""Flickr image-search provider."""

import os
from typing import Any

import requests

from external_sources.base import ImageProvider
from external_sources.normalization import normalize_image_result


class FlickrProvider(ImageProvider):
    """Search Flickr and preserve its original licensing metadata."""

    API_URL = "https://www.flickr.com/services/rest/"
    TIMEOUT = 15
    MAX_PAGE_SIZE = 100

    def __init__(
        self,
        api_key: str | None = None,
        session: requests.Session | None = None,
    ):
        self.api_key = (
            api_key if api_key is not None
            else os.environ.get("FLICKR_API_KEY", "")
        ).strip()

        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": "VectorForgeImageSearch/1.0"
        })

        self._licenses: dict[str, dict[str, str]] | None = None

    @property
    def name(self) -> str:
        return "flickr"

    def _request(self, method: str, **params: Any) -> dict[str, Any]:
        """Call Flickr REST API and validate its response."""

        response = self.session.get(
            self.API_URL,
            params={
                "method": method,
                "api_key": self.api_key,
                "format": "json",
                "nojsoncallback": 1,
                **params,
            },
            timeout=self.TIMEOUT,
        )
        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError("Invalid Flickr API response.")

        if payload.get("stat") == "fail":
            message = payload.get("message") or "Unknown Flickr API error."
            raise RuntimeError(f"Flickr API error: {message}")

        return payload

    def _get_licenses(self) -> dict[str, dict[str, str]]:
        """Retrieve Flickr's official licence ID/name/URL catalogue."""

        if self._licenses is not None:
            return self._licenses

        payload = self._request("flickr.photos.licenses.getInfo")
        raw_licenses = payload.get("licenses", {}).get("license", [])

        if not isinstance(raw_licenses, list):
            raise ValueError("Invalid Flickr licence catalogue.")

        licenses = {}

        for item in raw_licenses:
            if not isinstance(item, dict):
                continue

            license_id = str(item.get("id", "")).strip()
            if not license_id:
                continue

            licenses[license_id] = {
                "name": str(item.get("name") or "Unknown"),
                "url": str(item.get("url") or ""),
            }

        self._licenses = licenses
        return licenses

    def search(
        self,
        query: str,
        limit: int = 8,
        page: int = 1,
    ) -> list[dict[str, Any]]:
        """Search Flickr and return normalized image metadata."""

        query = str(query or "").strip()
        limit = int(limit)
        page = int(page)

        if page < 1:
            raise ValueError("Page must be at least 1.")

        if not query or limit <= 0 or not self.api_key:
            return []

        limit = min(limit, self.MAX_PAGE_SIZE)

        licenses = self._get_licenses()

        payload = self._request(
            "flickr.photos.search",
            text=query,
            per_page=limit,
            page=page,
            safe_search=1,
            content_type=1,
            media="photos",
            extras="url_m,url_l,license,owner_name,date_upload",
        )

        photos = payload.get("photos", {}).get("photo", [])

        if not isinstance(photos, list):
            raise ValueError("Flickr photos response must be a list.")

        normalized = []

        for photo in photos:
            if not isinstance(photo, dict):
                continue

            image_url = photo.get("url_l") or photo.get("url_m") or ""
            if not image_url:
                continue

            license_id = str(photo.get("license", "")).strip()
            license_info = licenses.get(license_id, {})

            title = str(photo.get("title") or "Untitled image")
            owner = str(photo.get("ownername") or "Not specified")
            photo_id = str(photo.get("id") or "")

            source_url = (
                f"https://www.flickr.com/photos/"
                f"{photo.get('owner', '')}/{photo_id}/"
                if photo_id and photo.get("owner")
                else ""
            )

            normalized.append(
                normalize_image_result(
                    self.name,
                    {
                        "provider_asset_id": photo_id or None,
                        "title": title,
                        "thumbnail": photo.get("url_m") or image_url,
                        "image_url": image_url,
                        "source_url": source_url,
                        "license": license_info.get("name", "Unknown"),
                        "license_url": license_info.get("url", ""),
                        "artist": owner,
                        "attribution": (
                            f"Photo by {owner} on Flickr"
                            if owner != "Not specified"
                            else ""
                        ),
                        "flickr_license_id": license_id,
                        "flickr_owner_id": str(photo.get("owner") or ""),
                        "date_upload": str(photo.get("dateupload") or ""),
                    },
                )
            )

            if len(normalized) >= limit:
                break

        return normalized
