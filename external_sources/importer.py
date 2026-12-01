"""Safe incremental import of externally sourced images."""

import fcntl
import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError


MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def _https_url(value):
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlsplit(value.strip())
        return parsed.scheme.lower() == "https" and bool(parsed.netloc)
    except ValueError:
        return False


def _license_details(item):
    """Return validated Creative Commons conditions, or None if unrecognized."""
    license_name = str(item.get("license") or "").casefold().strip()
    compact = re.sub(r"[\s_-]+", "", license_name)

    # Recognize the standard CC licence families and versions.
    aliases = {
        "cc01.0": ("CC0", "1.0"),
        "cczero1.0": ("CC0", "1.0"),
    }

    families = {
        "by": "CC BY",
        "bysa": "CC BY-SA",
        "bync": "CC BY-NC",
        "byncsa": "CC BY-NC-SA",
        "bynd": "CC BY-ND",
        "byncnd": "CC BY-NC-ND",
    }

    for family_code, family_name in families.items():
        for version in ("1.0", "2.0", "2.5", "3.0", "4.0"):
            version_code = version
            aliases[f"cc{family_code}{version_code}"] = (
                family_name, version
            )
            aliases[f"{family_code}{version_code}"] = (
                family_name, version
            )

    # Wikimedia public-domain declarations are distinct from CC0.
    # Require the original API fields; a display label alone is insufficient.
    provider_metadata = item.get("provider_metadata") or {}
    if (
        str(item.get("provider") or "").casefold() == "wikimedia"
        and compact == "publicdomain"
        and str(provider_metadata.get("License") or "").strip().casefold() == "pd"
        and str(provider_metadata.get("UsageTerms") or "").strip().casefold()
        == "public domain"
    ):
        return {
            "license_family": "Public Domain",
            "license_version": "",
            "commercial_use_allowed": True,
            "derivatives_allowed": True,
            "share_alike_required": False,
            "attribution_required": False,
            "canonical_license_url": None,
        }

    recognized = aliases.get(compact)

    if recognized is None:

        full_names = {
            "attribution": "by",
            "attributionsharealike": "bysa",
            "attributionnoncommercial": "bync",
            "attributionnoncommercialsharealike": "byncsa",
            "attributionnoderivatives": "bynd",
            "attributionnoderivs": "bynd",
            "attributionnoncommercialnoderivatives": "byncnd",
            "attributionnoncommercialnoderivs": "byncnd",
        }

        expanded = compact

        for prefix in ("creativecommons", "cc"):
            if expanded.startswith(prefix):
                expanded = expanded[len(prefix):]
                break

        expanded = expanded.removesuffix("license")
        expanded = expanded.removesuffix("licence")

        license_url = str(
            item.get("license_url") or ""
        ).strip()

        try:
            parsed_url = urlsplit(license_url)
        except ValueError:
            return None

        if (
            parsed_url.scheme.casefold() in ("http", "https")
            and parsed_url.netloc.casefold() == "creativecommons.org"
            and not parsed_url.query
            and not parsed_url.fragment
        ):

            match = re.fullmatch(
                r"/licenses/(by|by-sa|by-nc|by-nc-sa|by-nd|by-nc-nd)/(1\.0|2\.0|2\.5|3\.0|4\.0)/?",
                parsed_url.path,
            )

            if match:

                code, version = match.groups()
                code = code.replace("-", "")

                for full_name, family_code in full_names.items():

                    if (
                        family_code == code
                        and expanded in (
                            full_name,
                            full_name + version,
                        )
                    ):
                        recognized = (
                            families[code],
                            version,
                        )
                        break

    if recognized is None:
        return None

    family, version = recognized

    if family == "CC0":
        expected_url = (
            "https://creativecommons.org/publicdomain/zero/1.0/"
        )
        details = {
            "license_family": family,
            "license_version": version,
            "commercial_use_allowed": True,
            "derivatives_allowed": True,
            "share_alike_required": False,
            "attribution_required": False,
        }
    else:
        code = family.removeprefix("CC ")
        expected_url = (
            f"https://creativecommons.org/licenses/{code.lower()}/{version}/"
        )
        details = {
            "license_family": family,
            "license_version": version,
            "commercial_use_allowed": "NC" not in code,
            "derivatives_allowed": "ND" not in code,
            "share_alike_required": "SA" in code,
            "attribution_required": True,
        }

    details["canonical_license_url"] = expected_url
    return details


def _eligible_license(item):
    details = _license_details(item)

    if details is None:
        return False, (
            "Automatic import supports recognized Creative Commons licences "
            "and verified Wikimedia public-domain declarations. Unknown and "
            "All Rights Reserved images are blocked."
        )

    if not _https_url(item.get("source_url")):
        return False, "A valid HTTPS source page is required."

    # Public-domain declarations have no Creative Commons licence URL.
    # Validate the source host and original Wikimedia declaration instead.
    if details["license_family"] == "Public Domain":
        try:
            source = urlsplit(str(item.get("source_url") or ""))
        except ValueError:
            return False, "The Wikimedia source URL is invalid."

        if (
            source.scheme.casefold() != "https"
            or source.hostname != "commons.wikimedia.org"
            or not source.path.startswith("/wiki/File:")
            or source.username is not None
            or source.password is not None
        ):
            return False, (
                "A Wikimedia Commons file page is required for "
                "this public-domain declaration."
            )

        return True, ""

    license_url = str(item.get("license_url") or "").strip()
    expected_url = details["canonical_license_url"]

    try:
        actual_license_url = urlsplit(license_url)
        canonical_license_url = urlsplit(expected_url)
    except ValueError:
        return False, "The Creative Commons licence URL is invalid."

    license_url_matches = (
        actual_license_url.scheme.casefold() in ("http", "https")
        and actual_license_url.netloc.casefold()
        == canonical_license_url.netloc.casefold()
        and actual_license_url.path.rstrip("/")
        == canonical_license_url.path.rstrip("/")
        and not actual_license_url.query
        and not actual_license_url.fragment
    )

    if not license_url_matches:
        return False, (
            "Licence label and canonical Creative Commons URL do not match."
        )

    if details["attribution_required"] and not (
        str(item.get("artist") or "").strip()
        or str(item.get("attribution") or "").strip()
    ):
        return False, "This licence requires creator or attribution information."

    return True, ""

def _atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temp_name, path)

    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _read_mapping(mapping_file):
    if not mapping_file.is_file():
        raise FileNotFoundError(f"Mapping not found: {mapping_file}")

    data = json.loads(mapping_file.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise ValueError("Image mapping must be a JSON object.")

    mapping = {}

    for key, image_id in data.items():
        if (
            not isinstance(key, str)
            or not isinstance(image_id, int)
            or isinstance(image_id, bool)
            or image_id <= 0
        ):
            raise ValueError("Invalid image mapping entry.")

        mapping[key] = image_id

    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate image IDs found in mapping.")

    return mapping


def _find_duplicate(image_dir, mapping, digest):
    """Check all mapped images, including COCO and Visual Genome."""

    for key, image_id in mapping.items():
        if key.startswith(("coco/", "visual_genome/")):
            dataset, filename = key.split("/", 1)
            path = (
                image_dir.parent
                / "datasets"
                / dataset
                / "images"
                / filename
            )
        else:
            path = image_dir / key

        if not path.is_file():
            raise FileNotFoundError(
                f"Mapped image is missing; refusing import: {key}"
            )

        existing_digest = hashlib.sha256(path.read_bytes()).hexdigest()

        if existing_digest == digest:
            return image_id, key

    return None


def import_external_image(
    item,
    image_bytes,
    *,
    image_dir,
    mapping_file,
    db,
    embed_image_fn,
):
    """Import one eligible image and incrementally update VectorForge."""

    if not isinstance(item, dict):
        raise TypeError("Image metadata must be a dictionary.")

    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        raise ValueError("Downloaded image is empty or invalid.")

    image_bytes = bytes(image_bytes)

    if len(image_bytes) > MAX_IMAGE_BYTES:
        return {
            "status": "invalid_image",
            "reason": "Image exceeds the 25 MiB import limit.",
        }

    eligible, reason = _eligible_license(item)

    if not eligible:
        return {"status": "ineligible", "reason": reason}

    if not _https_url(item.get("image_url")):
        return {
            "status": "ineligible",
            "reason": "A valid HTTPS image URL is required.",
        }

    image_dir = Path(image_dir)
    mapping_file = Path(mapping_file)
    image_dir.mkdir(parents=True, exist_ok=True)
    mapping_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            image_format = probe.format
            width, height = probe.size

            if image_format not in SUPPORTED_FORMATS:
                return {
                    "status": "invalid_image",
                    "reason": "Only JPEG, PNG and WebP are supported.",
                }

            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                return {
                    "status": "invalid_image",
                    "reason": "Image dimensions are invalid or too large.",
                }

            probe.verify()

        with Image.open(io.BytesIO(image_bytes)) as source:
            source.load()
            rgb_image = source.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "status": "invalid_image",
            "reason": f"Invalid image data: {exc}",
        }

    digest = hashlib.sha256(image_bytes).hexdigest()
    extension = SUPPORTED_FORMATS[image_format]
    filename = f"external_{digest}{extension}"

    image_path = image_dir / filename
    sidecar_path = image_dir / f"{filename}.json"
    lock_path = mapping_file.with_suffix(".json.import.lock")

    files_created = []
    image_id = None
    vector_inserted = False

    with lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)

        try:
            mapping = _read_mapping(mapping_file)

            if len(db) != len(mapping):
                raise RuntimeError(
                    f"Database/mapping count mismatch: "
                    f"{len(db)} vectors vs {len(mapping)} mapped images."
                )

            duplicate = _find_duplicate(image_dir, mapping, digest)

            if duplicate:
                duplicate_id, duplicate_key = duplicate
                return {
                    "status": "duplicate",
                    "image_id": duplicate_id,
                    "key": duplicate_key,
                    "sha256": digest,
                }

            if filename in mapping or image_path.exists() or sidecar_path.exists():
                raise FileExistsError(f"Import target already exists: {filename}")

            image_id = max(mapping.values(), default=0) + 1
            vector = embed_image_fn(rgb_image)

            metadata = {
                "filename": filename,
                "type": "image",
                "provider": str(item.get("provider") or "unknown"),
                "provider_asset_id": str(item.get("provider_asset_id") or ""),
                "title": str(item.get("title") or "Untitled image"),
                "source_url": str(item.get("source_url") or ""),
                "image_url": str(item.get("image_url") or ""),
                "license": str(item.get("license") or ""),
                "license_url": str(item.get("license_url") or ""),
                **_license_details(item),
                "artist": str(item.get("artist") or ""),
                "attribution": str(item.get("attribution") or ""),
                "sha256": digest,
            }

            sidecar = (
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
            ).encode("utf-8")

            _atomic_write(image_path, image_bytes)
            files_created.append(image_path)

            _atomic_write(sidecar_path, sidecar)
            files_created.append(sidecar_path)

            db.upsert(image_id, vector, metadata)
            vector_inserted = True
            db.checkpoint()

            mapping[filename] = image_id

            mapping_bytes = (
                json.dumps(mapping, ensure_ascii=False, indent=2) + "\n"
            ).encode("utf-8")

            _atomic_write(mapping_file, mapping_bytes)

            fingerprint_synced = False
            fingerprint_error = None

            try:
                from fingerprint_cache import (
                    connect_cache,
                    upsert_fingerprint,
                    MAPPING_PATH,
                )

                if mapping_file.resolve() == MAPPING_PATH.resolve():

                    conn = connect_cache()

                    try:
                        with conn:
                            upsert_fingerprint(
                                conn,
                                image_id,
                                filename,
                                image_path,
                            )

                        fingerprint_synced = True

                    finally:
                        conn.close()

            except Exception as error:
                fingerprint_error = str(error)

            return {
                "fingerprint_synced": fingerprint_synced,
                "fingerprint_error": fingerprint_error,
                "status": "imported",
                "image_id": image_id,
                "key": filename,
                "sha256": digest,
                "count": len(mapping),
            }

        except Exception:
            if vector_inserted and image_id is not None:
                try:
                    db.delete(image_id)
                    db.checkpoint()
                except Exception:
                    pass

            for path in files_created:
                path.unlink(missing_ok=True)

            raise

        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
