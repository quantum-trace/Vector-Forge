"""Save validated external images to the Windows Desktop."""

import hashlib
import io
import json
import re
import subprocess

from pathlib import Path
from PIL import Image

from external_sources.importer import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    SUPPORTED_FORMATS,
    _eligible_license,
    _license_details,
)


def get_windows_desktop():

    windows_path = subprocess.check_output(
        [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            '[Environment]::GetFolderPath("Desktop")',
        ],
        text=True,
        timeout=15,
    ).strip()

    if not windows_path:
        raise RuntimeError("Windows Desktop could not be located.")

    linux_path = subprocess.check_output(
        ["wslpath", "-u", windows_path],
        text=True,
        timeout=10,
    ).strip()

    desktop = Path(linux_path)

    if not desktop.is_dir():
        raise FileNotFoundError("Windows Desktop is unavailable.")

    return desktop


def safe_filename(title, extension):

    name = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]',
        "_",
        str(title or "vectorforge_image"),
    ).strip(" ._")

    name = name[:100].rstrip(" .")

    if not name:
        name = "vectorforge_image"

    if name.lower().endswith(extension):
        name = name[:-len(extension)].rstrip(" .")

    reserved = {
        "CON", "PRN", "AUX", "NUL",
        *{f"COM{i}" for i in range(1, 10)},
        *{f"LPT{i}" for i in range(1, 10)},
    }

    if name.split(".")[0].upper() in reserved:
        name = "_" + name

    return name or "vectorforge_image"


def save_to_desktop(item, image_bytes, desktop=None):

    eligible, reason = _eligible_license(item)

    if not eligible:
        raise ValueError(reason)

    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("Invalid image bytes.")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds maximum file size.")

    with Image.open(io.BytesIO(image_bytes)) as image:

        image_format = image.format
        width, height = image.size

        if image_format not in SUPPORTED_FORMATS:
            raise ValueError("Unsupported image format.")

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions.")

        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds maximum dimensions.")

        image.verify()

    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()

    extension = SUPPORTED_FORMATS[image_format]

    desktop = (
        Path(desktop)
        if desktop is not None
        else get_windows_desktop()
    )

    stem = safe_filename(item.get("title"), extension)

    digest = hashlib.sha256(image_bytes).hexdigest()

    metadata = {
        "title": item.get("title"),
        "provider": item.get("provider"),
        "provider_asset_id": item.get("provider_asset_id"),
        "source_url": item.get("source_url"),
        "image_url": item.get("image_url"),
        "license": item.get("license"),
        "license_url": item.get("license_url"),
        "artist": item.get("artist"),
        "attribution": item.get("attribution"),
        "sha256": digest,
        **_license_details(item),
    }

    metadata_bytes = (
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ) + "\n"
    ).encode("utf-8")

    for number in range(10000):

        suffix = f"_{number}" if number else ""

        destination = desktop / f"{stem}{suffix}{extension}"

        sidecar = desktop / f"{destination.name}.json"

        if destination.exists() or sidecar.exists():
            continue

        created = []

        try:

            with destination.open("xb") as stream:
                created.append(destination)
                stream.write(image_bytes)

            with sidecar.open("xb") as stream:
                created.append(sidecar)
                stream.write(metadata_bytes)

            return {
                "status": "saved",
                "path": str(destination),
                "metadata_path": str(sidecar),
                "sha256": digest,
                "bytes": len(image_bytes),
            }

        except FileExistsError:

            for path in created:
                path.unlink(missing_ok=True)

            continue

        except Exception:

            for path in created:
                path.unlink(missing_ok=True)

            raise

    raise RuntimeError("Could not allocate a unique filename.")
