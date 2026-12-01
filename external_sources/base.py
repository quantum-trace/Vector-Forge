"""Common interface for external image-search providers."""

from abc import ABC, abstractmethod
from typing import Any


class ImageProvider(ABC):
    """Base class for external image-search providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique provider identifier."""

    @abstractmethod
    def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """
        Search for images and return normalized result dictionaries.

        Implementations should return:
            provider
            provider_asset_id
            title
            thumbnail
            image_url
            source_url
            license
            license_url
            artist
            attribution

        Provider-specific errors should be handled by the
        orchestration layer rather than hidden here.
        """
