"""Normalize external image metadata across providers."""

from typing import Any


def normalize_image_result(
    provider: str,
    item: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert a provider-specific image result into VectorForge's
    common external-image schema.
    """

    if not isinstance(item, dict):
        raise TypeError("Image result must be a dictionary.")

    if not provider or not isinstance(provider, str):
        raise ValueError("Provider name must be a non-empty string.")

    image_url = str(item.get("image_url") or "").strip()

    if not image_url:
        raise ValueError("Image result must contain an image URL.")

    known_fields = {
        "provider",
        "provider_asset_id",
        "title",
        "thumbnail",
        "image_url",
        "source_url",
        "license",
        "license_url",
        "artist",
        "attribution",
    }

    known_fields.add("provider_metadata")

    existing_metadata = item.get("provider_metadata") or {}

    if not isinstance(existing_metadata, dict):
        raise ValueError("Invalid provider metadata.")

    provider_metadata = dict(existing_metadata)

    provider_metadata.update({
        key: value
        for key, value in item.items()
        if key not in known_fields
    })

    asset_id = item.get("provider_asset_id")

    return {
        "provider": provider,
        "provider_asset_id": (
            str(asset_id) if asset_id is not None else None
        ),
        "title": str(item.get("title") or "Untitled image").strip(),
        "thumbnail": str(
            item.get("thumbnail") or image_url
        ).strip(),
        "image_url": image_url,
        "source_url": str(item.get("source_url") or "").strip(),
        "license": str(item.get("license") or "Unknown").strip(),
        "license_url": str(item.get("license_url") or "").strip(),
        "artist": str(item.get("artist") or "Not specified").strip(),
        "attribution": str(item.get("attribution") or "").strip(),
        "provider_metadata": provider_metadata,
    }
