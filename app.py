
from pathlib import Path
from html import unescape
import hashlib
import re
import json
import mimetypes
import os
import sys

import open_clip
import requests
import streamlit as st
import torch
from PIL import Image

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parent

CLOUD_ASSETS_ENABLED = (
    os.environ.get("VF_CLOUD_ASSETS", "0") == "1"
)

if CLOUD_ASSETS_ENABLED:
    from cloud_assets import initialize_cloud_resources

    try:
        with st.spinner("Preparing VectorForge resources..."):
            initialize_cloud_resources(PROJECT)

    except Exception as exc:
        st.error(f"Cloud resource initialization failed: {exc}")
        st.stop()


PUBLIC_DEMO = (
    os.environ.get("VF_PUBLIC_DEMO", "1") == "1"
)
MAPPING_FILE = PROJECT / "image_ids.json"
THEME_SETTINGS_FILE = PROJECT / "theme_settings.json"
DB_DIR = PROJECT / "data" / "images"

# Override these paths through environment variables when needed.
VECTORFORGE_ROOT = Path(
    os.environ.get(
        "VECTORFORGE_ROOT",
        str(PROJECT / "VectorForge"),
    )
).expanduser()

VECTORFORGE_BINDINGS = Path(
    os.environ.get(
        "VECTORFORGE_BINDINGS",
        str(VECTORFORGE_ROOT / "bindings" / "python"),
    )
).expanduser()

VECTORFORGE_LIBRARY = Path(
    os.environ.get(
        "VECTORFORGE_LIB",
        str(VECTORFORGE_ROOT / "build" / "libvectorforge.so"),
    )
).expanduser()

sys.path.insert(0, str(VECTORFORGE_BINDINGS))
os.environ["VECTORFORGE_LIB"] = str(VECTORFORGE_LIBRARY)

from build_vectorforge import ensure_vectorforge_built

VECTORFORGE_LIBRARY = ensure_vectorforge_built()
os.environ["VECTORFORGE_LIB"] = str(VECTORFORGE_LIBRARY)

import vectorforge as vf

from external_sources.openverse import OpenverseProvider
from external_sources.flickr import FlickrProvider
from external_sources.wikimedia import WikimediaProvider
from external_sources.search import search_external_images
from external_sources.importer import import_external_image
from external_sources import importer as image_importer
from external_retrieval import rank_external_candidates



@st.cache_data(ttl=300, show_spinner=False)
def search_wikimedia_images(
    query,
    limit=8,
    continuation=None,
    return_page=False,
):
    """Search Wikimedia Commons and return image metadata."""
    endpoint = "https://commons.wikimedia.org/w/api.php"

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": min(max(int(limit), 1), 20),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 480,
        "format": "json",
        "origin": "*",
    }

    if continuation:
        params.update(continuation)

    headers = {
        "User-Agent": "VectorForgeImageSearch/1.0 (image search app)"
    }

    try:
        response = requests.get(
            endpoint,
            params=params,
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()

        if "error" in payload:
            raise ValueError(
                str(payload["error"].get("info", "Wikimedia API error"))
            )

        results = []
        seen_titles = set()
        seen_urls = set()

        query_terms = {
            term.casefold()
            for term in re.findall(r"[a-zA-Z0-9]+", query)
            if len(term) > 1
        }

        # Expand common fruit names with botanical and descriptive synonyms.
        query_expansions = {
            "strawberry": {"strawberry", "strawberries", "fragaria", "berry", "fruit"},
            "strawberries": {"strawberry", "strawberries", "fragaria", "berry", "fruit"},
            "apple": {"apple", "malus", "fruit"},
            "banana": {"banana", "musa", "fruit"},
            "orange": {"orange", "citrus", "fruit"},
            "mango": {"mango", "mangifera", "fruit"},
            "grape": {"grape", "vitis", "fruit"},
            "peach": {"peach", "prunus", "fruit"},
            "pear": {"pear", "pyrus", "fruit"},
            "cherry": {"cherry", "prunus", "fruit"},
            "blueberry": {"blueberry", "vaccinium", "berry", "fruit"},
            "raspberry": {"raspberry", "rubus", "berry", "fruit"},
            "lemon": {"lemon", "citrus", "fruit"},
        }

        expanded_terms = set(query_terms)
        for term in query_terms:
            expanded_terms.update(query_expansions.get(term, set()))

        is_fruit_query = any(
            term in query_expansions
            for term in query_terms
        )

        for item in payload.get("query", {}).get("pages", {}).values():
            info_list = item.get("imageinfo", [])
            if not info_list:
                continue

            info = info_list[0]
            metadata = info.get("extmetadata", {})
            title = item.get("title", "Untitled image")
            image_url = info.get("url", "")
            thumbnail = info.get("thumburl") or image_url

            normalized_title = re.sub(r"\\s+", " ", title).strip().casefold()
            normalized_url = image_url.split("?", 1)[0].rstrip("/").casefold()

            if (
                not image_url
                or normalized_title in seen_titles
                or normalized_url in seen_urls
            ):
                continue

            seen_titles.add(normalized_title)
            seen_urls.add(normalized_url)

            def metadata_value(key):
                value = metadata.get(key, {})
                return value.get("value", "") if isinstance(value, dict) else ""

            searchable_text = (
                f"{title} {metadata_value('ObjectName')} "
                f"{metadata_value('ImageDescription')}"
            ).casefold()

            title_lower = title.casefold()
            matched_terms = {
                term for term in expanded_terms if term in searchable_text
            }
            relevance_score = len(matched_terms) * 2

            # Strongly prefer explicit fruit/berry titles over leaf specimens.
            fruit_match = any(
                term in searchable_text
                for term in ("fruit", "berry", "strawberry", "strawberries")
            )
            leaf_match = any(
                term in searchable_text
                for term in (
                    "leaf", "leaves", "foliage", "herbarium",
                    "leaflet", "plant specimen"
                )
            )

            if is_fruit_query and fruit_match:
                relevance_score += 10
            if is_fruit_query and leaf_match:
                relevance_score -= 6
            if any(term in title_lower for term in query_terms):
                relevance_score += 3

            results.append({
                "title": title,
                "thumbnail": thumbnail,
                "image_url": image_url,
                "source_url": info.get("descriptionurl", ""),
                "provider_asset_id": str(item.get("pageid") or title),
                "license": metadata_value("LicenseShortName") or "Check source page",
                "license_url": metadata_value("LicenseUrl"),
                "artist": metadata_value("Artist") or "Not specified",
                "attribution": metadata_value("Attribution"),
                "License": metadata_value("License"),
                "UsageTerms": metadata_value("UsageTerms"),
                "_relevance_score": relevance_score,
            })

        results.sort(
            key=lambda result: result["_relevance_score"],
            reverse=True,
        )

        # Limit repetitive herbarium/leaf specimen results.
        # Keep fruit images unaffected by this grouping rule.
        filtered_results = []
        leaf_group_counts = {}
        seen_normalized_titles = set()

        for result in results:
            title = result.get("title", "")
            normalized_title = re.sub(
                r"\\bimg[-_ ]?\\d+\\b", "img-N", title.casefold()
            )
            normalized_title = re.sub(r"\\s+", " ", normalized_title).strip()

            if normalized_title in seen_normalized_titles:
                continue
            seen_normalized_titles.add(normalized_title)

            title_lower = title.casefold()
            is_leaf_specimen = any(
                term in title_lower
                for term in ("herbarium", "leaf specimen", "fragaria vesca")
            )
            is_fruit_result = any(
                term in title_lower
                for term in ("fruit", "strawberry", "strawberries", "berry")
            )

            if is_leaf_specimen and not is_fruit_result:
                group_key = re.sub(
                    r"\\bimg[-_ ]?\\d+\\b", "img-N", title_lower
                )
                count = leaf_group_counts.get(group_key, 0)
                if count >= 2:
                    continue
                leaf_group_counts[group_key] = count + 1

            filtered_results.append(result)

        for result in filtered_results:
            result.pop("_relevance_score", None)

        if return_page:
            return {
                "results": filtered_results,
                "continuation": payload.get("continue"),
            }

        return filtered_results

    except (requests.RequestException, ValueError) as exc:
        return {"error": str(exc)}


@st.cache_resource
def get_external_image_providers():
    """Initialize and reuse external image-search providers."""
    return [
        WikimediaProvider(search_wikimedia_images),
        OpenverseProvider(),
        FlickrProvider(),
    ]


def search_external_image_sources(query, limit=8):
    """Search all configured external image providers."""
    return search_external_images(
        query,
        providers=get_external_image_providers(),
        limit=limit,
    )



def start_external_prefetch(query):
    """Start provider network requests during local computation."""

    from concurrent.futures import ThreadPoolExecutor
    from external_sources.replenishment import prefetch_provider_page

    if not query or not query.strip():
        return {}

    providers = get_external_image_providers()

    executor = ThreadPoolExecutor(max_workers=3)

    try:
        futures = {
            provider.name: executor.submit(
                prefetch_provider_page,
                provider,
                query.strip(),
                6,
            )
            for provider in providers
        }
    finally:
        executor.shutdown(wait=False)

    print("EXTERNAL PREFETCH STARTED:", query, flush=True)

    return futures


def search_external_adaptively(
    query,
    reference_vector,
    model,
    preprocess,
    limit,
    verify_query=None,
    prefetched_pages=None,
    semantic_vector=None,
    query_variants=None,
):
    """Retrieve additional verified external results when needed."""

    from external_sources.replenishment import (
        replenish_external_results,
    )
    import hashlib

    seen_content = set()

    def rank_batch(candidates, remaining):

        report = rerank_external_report(
            {
                "results": candidates,
                "provider_errors": {},
            },
            reference_vector,
            model,
            preprocess,
            limit=min(len(candidates), remaining + 2),
            max_candidates=len(candidates),
            query=verify_query,
            semantic_vector=semantic_vector,
        )

        unique_results = []

        for item in report["results"]:

            image_bytes = item.get("_validated_image_bytes")

            if not isinstance(image_bytes, bytes) or not image_bytes:
                continue

            digest = hashlib.sha256(image_bytes).hexdigest()

            if digest in seen_content:
                continue

            seen_content.add(digest)
            unique_results.append(item)

            if len(unique_results) >= remaining:
                break

        return unique_results

    report = replenish_external_results(
        query=query,
        providers=get_external_image_providers(),
        rank_batch=rank_batch,
        target=limit,
        page_size=6,
        max_rounds=2,
        max_candidates=36,
        prefetched_pages=prefetched_pages,
        query_variants=query_variants,
    )

    score_key = (
        "_hybrid_score"
        if verify_query
        else "_clip_similarity"
    )

    report["results"].sort(
        key=lambda item: item.get(
            score_key,
            item.get("_clip_similarity", 0.0),
        ),
        reverse=True,
    )

    print(
        "FINAL EXTERNAL REPLENISHMENT:",
        report["replenishment"],
        flush=True,
    )

    return report


def rerank_external_report(
    report,
    reference_vector,
    model,
    preprocess,
    limit,
    max_candidates=40,
    query=None,
    semantic_vector=None,
):
    """Rank and verify external images using their visual content."""

    def fetch_candidate(item):
        return fetch_external_image(
            item.get("image_url") or "",
            item.get("thumbnail") or "",
            item.get("source_url") or "",
        )

    from external_duplicate_filter import ExternalDuplicateChecker

    duplicate_checker = None

    try:
        duplicate_checker = ExternalDuplicateChecker(
            get_collection(),
            load_mapping(),
        )
    except Exception as exc:
        print(
            "External duplicate checker unavailable:",
            str(exc),
            flush=True,
        )

    candidates = exclude_previously_imported_external_results(
        report.get("results", [])
    )

    from external_sources.importer import (
        _eligible_license,
        _https_url,
    )

    eligible_candidates = []
    download_rejections = []

    for item in candidates:
        eligible, reason = _eligible_license(item)

        if eligible and not _https_url(item.get("image_url")):
            eligible = False
            reason = "A valid HTTPS image URL is required."

        if eligible:
            eligible_candidates.append(item)
        else:
            download_rejections.append({
                "title": item.get("title"),
                "provider": item.get("provider"),
                "license": item.get("license"),
                "reason": reason,
            })

    report["download_eligibility"] = {
        "total_candidates": len(candidates),
        "eligible_candidates": len(eligible_candidates),
        "rejected_candidates": len(download_rejections),
        "rejections": download_rejections,
    }

    print(
        "EXTERNAL DOWNLOAD ELIGIBILITY:",
        {
            "total": len(candidates),
            "eligible": len(eligible_candidates),
            "rejected": len(download_rejections),
        },
        flush=True,
    )

    candidates = eligible_candidates

    relevance_engine = None

    if query is not None and query.strip():
        relevance_engine = (
            get_local_hybrid_engine().relevance_engine
        )

    report["results"] = rank_external_candidates(
        candidates=candidates,
        reference_vector=reference_vector,
        model=model,
        preprocess=preprocess,
        fetch_image=fetch_candidate,
        limit=limit,
        max_candidates=max_candidates,
        duplicate_checker=duplicate_checker,
        relevance_engine=relevance_engine,
        query=query,
        relevance_threshold=0.35,
        verification_batch_size=2,
        semantic_vector=semantic_vector,
    )

    if duplicate_checker is not None:
        report["duplicate_detection"] = duplicate_checker.report()

    return report


@st.cache_data(ttl=600, show_spinner=False)
def fetch_external_image(url, fallback_url="", referer=""):
    """Fetch original image bytes, retrying temporary failures and then fallback."""
    import time
    from PIL import Image
    from urllib.parse import urlsplit, urlunsplit

    import os

    disk_cache = None
    cache_key = None

    if os.environ.get("VF_EXTERNAL_CACHE", "0") == "1":
        try:
            import external_image_cache as disk_cache

            cache_key = disk_cache.make_key(
                url, fallback_url, referer
            )

            cached_bytes = disk_cache.load_image(
                cache_key
            )

            if cached_bytes is not None:
                print(
                    "EXTERNAL IMAGE CACHE HIT",
                    flush=True,
                )
                return cached_bytes

            print(
                "EXTERNAL IMAGE CACHE MISS",
                flush=True,
            )

        except Exception as exc:
            print(
                "EXTERNAL CACHE READ ERROR:",
                type(exc).__name__,
                flush=True,
            )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/130.0.0.0 Safari/537.36"
        ),
        "Referer": referer or "https://commons.wikimedia.org/",
    }

    def clean_image_url(value):
        if not value:
            return ""

        parts = urlsplit(value)

        if parts.scheme not in ("http", "https") or not parts.netloc:
            return ""

        # Preserve query parameters because some providers use signed URLs.
        # Remove fragments because they are not needed for HTTP requests.
        return urlunsplit((
            parts.scheme,
            parts.netloc,
            parts.path,
            parts.query,
            "",
        ))

    last_error = None
    candidates = [
        clean_image_url(url),
        clean_image_url(fallback_url),
    ]

    for candidate in dict.fromkeys(candidates):
        if not candidate:
            continue

        for attempt in range(2):
            try:
                import os

                if os.environ.get("VF_HTTP_REUSE", "0") == "1":
                    from external_http_session import reusable_get
                    request_get = reusable_get
                else:
                    request_get = requests.get

                response = request_get(
                    candidate,
                    headers=headers,
                    timeout=(3, 5),
                )

                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < 1:
                        retry_after = response.headers.get("Retry-After", "")
                        try:
                            delay = min(float(retry_after), 1)
                        except (ValueError, TypeError):
                            delay = 2 ** attempt
                        time.sleep(max(delay, 1))
                        continue

                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                if not content_type.startswith("image/"):
                    raise ValueError("The server did not return image data.")
                from io import BytesIO
                from PIL import Image
                from external_sources.importer import (
                    MAX_IMAGE_BYTES,
                    MAX_IMAGE_PIXELS,
                    SUPPORTED_FORMATS,
                )

                image_bytes = response.content

                if not image_bytes:
                    raise ValueError("Empty image response.")

                if len(image_bytes) > MAX_IMAGE_BYTES:
                    raise ValueError("Image exceeds import size limit.")

                with Image.open(BytesIO(image_bytes)) as probe:

                    if probe.format not in SUPPORTED_FORMATS:
                        raise ValueError("Unsupported image format.")

                    width, height = probe.size

                    if (
                        width <= 0
                        or height <= 0
                        or width * height > MAX_IMAGE_PIXELS
                    ):
                        raise ValueError("Invalid image dimensions.")

                    probe.verify()

                with Image.open(BytesIO(image_bytes)) as decoded:
                    decoded.load()

                if disk_cache is not None and cache_key is not None:
                    try:
                        disk_cache.save_image(cache_key, image_bytes)
                    except Exception as exc:
                        print(
                            "EXTERNAL CACHE WRITE ERROR:",
                            type(exc).__name__,
                            flush=True,
                        )
                return image_bytes

            except (
                requests.RequestException,
                ValueError,
                OSError,
                Image.DecompressionBombError,
            ) as exc:
                last_error = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                temporary_failure = isinstance(
                    exc,
                    (
                        requests.exceptions.Timeout,
                        requests.exceptions.ConnectionError,
                    ),
                )

                if (
                    temporary_failure
                    or status == 429
                    or (status and status >= 500)
                ):
                    if attempt < 1:
                        time.sleep(2 ** attempt)
                        continue
                break

    raise ValueError(f"Could not fetch image from either URL: {last_error}")


def clean_metadata_text(value):
    """Convert HTML metadata into readable plain text."""
    if not value:
        return ""
    value = unescape(str(value))
    value = re.sub(r"<[^>]*>", " ", value)
    return " ".join(value.split()).strip()


def exclude_previously_imported_external_results(results):
    """Hide external assets already imported into the local image library."""
    from urllib.parse import urlsplit, urlunsplit

    imported_assets = set()
    imported_sources = set()
    imported_urls = set()

    def clean_url(value):
        if not value:
            return ""
        try:
            parts = urlsplit(str(value).strip())
            if parts.scheme not in ("http", "https") or not parts.netloc:
                return ""
            return urlunsplit((
                parts.scheme.casefold(),
                parts.netloc.casefold(),
                parts.path.rstrip("/"),
                parts.query,
                "",
            ))
        except ValueError:
            return ""

    image_dir = PROJECT / "images"

    for sidecar in image_dir.glob("external_*.json"):
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        provider = str(metadata.get("provider") or "").casefold().strip()
        asset_id = str(metadata.get("provider_asset_id") or "").strip()

        if provider and asset_id:
            imported_assets.add((provider, asset_id))

        source_url = clean_url(metadata.get("source_url"))
        image_url = clean_url(metadata.get("image_url"))

        if provider and source_url:
            imported_sources.add((provider, source_url))

        if provider and image_url:
            imported_urls.add((provider, image_url))

    filtered = []

    for item in results:
        provider = str(item.get("provider") or "").casefold().strip()
        asset_id = str(item.get("provider_asset_id") or "").strip()
        source_url = clean_url(item.get("source_url"))
        image_url = clean_url(item.get("image_url"))

        already_imported = (
            (provider and asset_id and (provider, asset_id) in imported_assets)
            or (provider and source_url and (provider, source_url) in imported_sources)
            or (provider and image_url and (provider, image_url) in imported_urls)
        )

        if not already_imported:
            filtered.append(item)

    from external_sources.download_history import (
        exclude_downloaded_assets,
    )

    return exclude_downloaded_assets(filtered)


def show_external_results(results):
    """Independent local import and browser download."""

    history_warning = st.session_state.pop(
        "external_history_warning", None
    )

    if history_warning:
        st.warning(history_warning)

    success = st.session_state.pop(
        "external_download_success", None
    )

    if success:
        st.success(
            "Image added to local collection successfully."
            if success["status"] == "imported"
            else "Image already exists in your local collection."
        )


    if success and success.get("desktop_path"):
        st.success(
            "Saved to Desktop: " + success["desktop_path"]
        )

    if isinstance(results, dict) and "error" in results:
        st.warning(f"External image search failed: {results['error']}")
        return

    if not results:
        st.info(
            "No external images were retrieved or passed semantic ranking."
        )
        return

    results = exclude_previously_imported_external_results(results)

    results = [
        item for item in results
        if isinstance(item.get("_validated_image_bytes"), bytes)
        and item["_validated_image_bytes"]
        and image_importer._eligible_license(item)[0]
        and image_importer._https_url(item.get("image_url"))
    ]

    if not results:
        st.info("All matching external images are already in your library.")
        return

    st.markdown("### Additional image results")
    st.caption(
        "Download images directly to your device."
        if PUBLIC_DEMO else
        "Download images to your Desktop and automatically "
        "add them to your local collection."
    )

    def import_on_download(
        item, image_bytes, result_key, desktop_filename=None
    ):
        """Import locally and optionally export to Desktop."""

        if PUBLIC_DEMO:
            return

        try:
            metadata = {
                key: value
                for key, value in item.items()
                if not key.startswith("_")
            }

            desktop_path = None

            if desktop_filename is not None:
                from external_sources.desktop_export import (
                    save_image_to_desktop,
                )

                desktop_path = save_image_to_desktop(
                    image_bytes,
                    desktop_filename,
                )

            result = import_external_image(
                metadata,
                image_bytes,
                image_dir=PROJECT / "images",
                mapping_file=MAPPING_FILE,
                db=get_collection(),
                embed_image_fn=lambda image: embed_image(
                    image, model, preprocess
                ),
            )

            if result["status"] not in {"imported", "duplicate"}:
                raise RuntimeError(
                    result.get("reason", "Library import failed.")
                )

            from external_sources.download_history import (
                record_download,
                asset_keys,
            )

            if desktop_path is not None:
                result["desktop_path"] = str(desktop_path)

            history_error = None

            try:
                record_download(metadata, result)

            except Exception as exc:
                history_error = str(exc)

            # Remove the downloaded asset from current session results.
            downloaded_keys = asset_keys(metadata)

            st.session_state.external_results = [
                candidate
                for candidate in st.session_state.get(
                    "external_results", []
                )
                if not downloaded_keys.intersection(
                    asset_keys(candidate)
                )
            ]

            if history_error:
                st.session_state["external_history_warning"] = (
                    "Image imported, but persistent "
                    "import history could not be updated: "
                    + history_error
                )

            st.session_state[result_key] = result
            st.session_state["external_download_success"] = result

            if result["status"] == "imported":
                load_mapping.clear()

        except Exception as exc:

            reason = str(exc)

            st.session_state[result_key] = {
                "status": "error",
                "reason": reason,
            }


    columns_per_row = 4

    for start in range(0, len(results), columns_per_row):
        row_results = results[start:start + columns_per_row]
        columns = st.columns(columns_per_row)

        for offset, item in enumerate(row_results):
            with columns[offset]:
                with st.container(border=True):
                    thumbnail = item.get("thumbnail") or item.get("image_url")

                    image_bytes = item["_validated_image_bytes"]

                    st.image(
                        image_bytes,
                        use_container_width=True,
                    )

                    title = clean_metadata_text(
                        item.get("title", "Untitled image")
                    )
                    st.markdown(f"**{title}**")

                    provider = clean_metadata_text(
                        item.get("provider", "Unknown source")
                    )
                    st.caption(f"Source: {provider.title()}")

                    license_name = clean_metadata_text(
                        item.get("license", "Unknown")
                    )
                    artist = clean_metadata_text(item.get("artist", ""))
                    attribution = clean_metadata_text(
                        item.get("attribution", "")
                    )

                    st.caption(f"Licence: {license_name}")

                    # Make important licence conditions visible on each card.
                    compact_license = re.sub(
                        r"[\s_-]+", "", license_name.casefold()
                    )
                    conditions = []
                    if "nc" in compact_license:
                        conditions.append("Non-commercial use only")
                    if "nd" in compact_license:
                        conditions.append("No derivatives")
                    if "sa" in compact_license:
                        conditions.append("Share-alike required")
                    provider_metadata = item.get("provider_metadata") or {}
                    is_verified_public_domain = (
                        str(item.get("provider") or "").casefold() == "wikimedia"
                        and compact_license == "publicdomain"
                        and str(provider_metadata.get("License") or "").strip().casefold() == "pd"
                        and str(provider_metadata.get("UsageTerms") or "").strip().casefold()
                        == "public domain"
                    )
                    if (
                        compact_license not in {"cc01.0", "cczero1.0"}
                        and not is_verified_public_domain
                    ):
                        conditions.append("Creator attribution required")
                    if conditions:
                        st.caption("Conditions: " + " · ".join(conditions))

                    if artist and artist != "Not specified":
                        st.caption(f"Creator: {artist}")

                    if attribution:
                        st.caption(attribution)

                    image_url = item.get("image_url") or thumbnail or ""

                    if not image_url:
                        st.warning("No image URL provided.")
                        continue

                    button_id = hashlib.sha256(
                        image_url.encode("utf-8")
                    ).hexdigest()[:16]

                    result_key = f"external_import_result_{button_id}"

                    # Display the outcome of the previous click.
                    previous = st.session_state.get(result_key)

                    if previous:
                        if previous["status"] == "imported":
                            st.success(
                                f"Added to local collection as image "
                                f"#{previous['image_id']}."
                            )
                        elif previous["status"] == "duplicate":
                            st.info(
                                "This image already exists in "
                                f"your library as image #{previous['image_id']}."
                            )
                        elif previous["status"] == "error":
                            st.error(
                                f"Library import failed: {previous['reason']}"
                            )
                        elif previous["status"] == "ineligible":
                            st.warning(previous["reason"])

                    eligible, reason = image_importer._eligible_license(item)

                    if not eligible:
                        st.button(
                            "＋ Add to Local Collection",
                            key=f"external_download_{button_id}",
                            disabled=True,
                            use_container_width=True,
                        )
                        st.caption(f"Unavailable: {reason}")
                        continue

                    # Streamlit needs the bytes ready before rendering its
                    # native browser download button. fetch_external_image
                    # is cached, so reruns do not normally repeat the request.
                    try:
                        image_bytes = item["_validated_image_bytes"]

                        from PIL import Image
                        import io

                        with Image.open(io.BytesIO(image_bytes)) as image:
                            image_format = image.format

                        formats = {
                            "JPEG": (".jpg", "image/jpeg"),
                            "PNG": (".png", "image/png"),
                            "WEBP": (".webp", "image/webp"),
                        }

                        if image_format not in formats:
                            raise ValueError(
                                "Only JPEG, PNG and WEBP images are supported."
                            )

                        extension, mime_type = formats[image_format]

                        filename = re.sub(
                            r'[<>:"/\\|?*]',
                            "_",
                            title,
                        ).strip(" ._") or "vectorforge_image"

                        if not filename.lower().endswith(extension):
                            filename += extension

                        st.button(
                            label="＋ Add to Local Collection",
                            key=f"external_download_{button_id}",
                            disabled=PUBLIC_DEMO,
                            on_click=import_on_download,
                            args=(item, image_bytes, result_key),
                            use_container_width=True,
                        )

                        if PUBLIC_DEMO:
                            st.download_button(
                                label="⬇ Download Image",
                                data=image_bytes,
                                file_name=filename,
                                mime=mime_type,
                                key=f"external_manual_download_{button_id}",
                                on_click="ignore",
                                use_container_width=True,
                            )
                        else:
                            st.button(
                                label="⬇ Download Image",
                                key=f"external_manual_download_{button_id}",
                                on_click=import_on_download,
                                args=(
                                    item,
                                    image_bytes,
                                    result_key,
                                    filename,
                                ),
                                use_container_width=True,
                            )

                    except Exception as exc:
                        st.error(f"Image download unavailable: {exc}")

                    st.caption(
                        "Please follow the image licence and attribution requirements."
                        if PUBLIC_DEMO else
                        "Licence and attribution information is retained "
                        "when added to your library."
                    )

def load_theme_settings():
    """Load saved custom theme colors, falling back safely."""
    defaults = {
        "bg": "#F4EFE6",
        "surface": "#FFFCF6",
        "accent": "#8B6F47",
        "text": "#302B25",
        "muted": "#756B5F",
        "border": "#E7DED0",
        "button_text": "#FFFFFF",
    }

    try:
        with THEME_SETTINGS_FILE.open("r", encoding="utf-8") as file:
            saved = json.load(file)

        for key in defaults:
            value = saved.get(key, defaults[key])
            if (
                isinstance(value, str)
                and len(value) == 7
                and value.startswith("#")
                and all(c in "0123456789abcdefABCDEF" for c in value[1:])
            ):
                defaults[key] = value
    except (OSError, json.JSONDecodeError, AttributeError):
        pass

    return defaults


def save_theme_settings(settings):
    """Persist custom theme colors to a local JSON file."""
    THEME_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with THEME_SETTINGS_FILE.open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)


# --------------------------------------------------
# Themes
# --------------------------------------------------

THEMES = {
    "Midnight Charcoal": {
        "bg": "#111318",
        "surface": "#1B1E26",
        "accent": "#8B9CF6",
        "text": "#F3F4F6",
        "muted": "#A1A6B5",
        "border": "#303440",
        "button_text": "#111318",
    },
    "OLED Black": {
        "bg": "#000000",
        "surface": "#121212",
        "accent": "#A78BFA",
        "text": "#F5F5F5",
        "muted": "#AAAAAA",
        "border": "#292929",
        "button_text": "#111111",
    },
    "Emerald Dark": {
        "bg": "#0B1512",
        "surface": "#14231D",
        "accent": "#34D399",
        "text": "#E7F7EF",
        "muted": "#9DB9AC",
        "border": "#294438",
        "button_text": "#0B1512",
    },
    "Deep Ocean": {
        "bg": "#0A1424",
        "surface": "#14253A",
        "accent": "#38BDF8",
        "text": "#EAF5FF",
        "muted": "#A4BBD2",
        "border": "#263F5B",
        "button_text": "#0A1424",
    },
    "Violet Night": {
        "bg": "#151020",
        "surface": "#241A35",
        "accent": "#C084FC",
        "text": "#F5EEFF",
        "muted": "#B8A9CC",
        "border": "#413052",
        "button_text": "#151020",
    },
    "Clean Light": {
        "bg": "#F4EFE6",
        "surface": "#FFFCF6",
        "accent": "#8B6F47",
        "text": "#302B25",
        "muted": "#756B5F",
        "border": "#E7DED0",
        "button_text": "#FFFFFF",
    },
}


# --------------------------------------------------
# Page setup
# --------------------------------------------------

st.set_page_config(
    page_title="VectorForge | Image Search",
    page_icon="🔎",
    layout="wide",
)

with st.sidebar:
    st.markdown("## ◈ VectorForge")
    st.caption("AI-powered visual discovery")
    st.divider()

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Search"

    if st.session_state.active_page == "Search":
        if st.button("ⓘ About VectorForge", use_container_width=True):
            st.session_state.active_page = "About"
            st.rerun()
    else:
        if st.button("← Back to Search", use_container_width=True):
            st.session_state.active_page = "Search"
            st.rerun()

    st.divider()

    theme_options = list(THEMES.keys()) + ["Custom Theme"]

    if "selected_theme" not in st.session_state:
        try:
            with THEME_SETTINGS_FILE.open("r", encoding="utf-8") as file:
                saved_settings = json.load(file)
            saved_theme = saved_settings.get("selected_theme", "Midnight Charcoal")
        except (OSError, json.JSONDecodeError):
            saved_theme = "Midnight Charcoal"

        st.session_state.selected_theme = (
            saved_theme if saved_theme in theme_options else "Midnight Charcoal"
        )

    def remember_theme_selection():
        st.session_state.selected_theme = st.session_state.theme_selector
        try:
            saved = load_theme_settings()
            saved["selected_theme"] = st.session_state.theme_selector
            save_theme_settings(saved)
        except OSError:
            pass

    theme_name = st.selectbox(
        "Appearance",
        theme_options,
        index=theme_options.index(st.session_state.selected_theme),
        key="theme_selector",
        on_change=remember_theme_selection,
    )
    st.session_state.selected_theme = theme_name

    if "custom_theme_colors" not in st.session_state:
        st.session_state.custom_theme_colors = load_theme_settings()

    if theme_name == "Custom Theme":
        st.markdown("### Customize colors")
        color_labels = {
            "bg": "Background",
            "surface": "Cards & surfaces",
            "accent": "Accent & buttons",
            "text": "Main text",
            "muted": "Muted text",
            "border": "Borders",
        }

        for color_key, label in color_labels.items():
            st.session_state.custom_theme_colors[color_key] = st.color_picker(
                label,
                value=st.session_state.custom_theme_colors[color_key],
                key=f"custom_color_{color_key}",
            )

        st.session_state.custom_theme_colors["button_text"] = (
            "#FFFFFF"
            if st.session_state.custom_theme_colors["accent"].lower()
            in {"#8b6f47", "#4f46e5", "#8b9cf6", "#a78bfa", "#c084fc", "#38bdf8", "#34d399"}
            else "#111111"
        )

        if st.button("Save custom theme", use_container_width=True):
            try:
                save_theme_settings(st.session_state.custom_theme_colors)
                st.success("Custom theme saved!")
            except OSError as exc:
                st.error(f"Could not save theme: {exc}")

        if st.button("Reset custom colors", use_container_width=True):
            defaults = {
                "bg": "#F4EFE6",
                "surface": "#FFFCF6",
                "accent": "#8B6F47",
                "text": "#302B25",
                "muted": "#756B5F",
                "border": "#E7DED0",
                "button_text": "#FFFFFF",
            }
            defaults["selected_theme"] = st.session_state.get(
                "selected_theme", "Custom Theme"
            )
            save_theme_settings(defaults)
            st.session_state.custom_theme_colors = {
                key: value for key, value in defaults.items()
                if key != "selected_theme"
            }
            for color_key in ("bg", "surface", "accent", "text", "muted", "border"):
                st.session_state.pop(f"custom_color_{color_key}", None)
            st.rerun()

theme = (
    st.session_state.custom_theme_colors
    if theme_name == "Custom Theme"
    else THEMES[theme_name]
)

st.markdown(
    f"""
    <style>
    :root {{
        color-scheme: {"light" if theme_name == "Clean Light" else "dark"};
    }}

    .stApp {{
        background: {theme["bg"]};
        color: {theme["text"]};
    }}

    [data-testid="stHeader"] {{
        background: {theme["bg"]};
    }}

    [data-testid="stSidebar"] {{
        background: {theme["surface"]};
        border-right: 1px solid {theme["border"]};
    }}

    [data-testid="stSidebar"] * {{
        color: {theme["text"]};
    }}

    /* Warm Beige: match the Appearance dropdown to the accent button */
    {"""
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        background-color: #8B6F47 !important;
        border-color: #8B6F47 !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] div,
    [data-testid="stSelectbox"] [data-baseweb="select"] span,
    [data-testid="stSelectbox"] [data-baseweb="select"] input {{
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] svg {{
        fill: #FFFFFF !important;
        color: #FFFFFF !important;
    }}

    [data-baseweb="popover"] [role="option"] {{
        color: #302B25 !important;
    }}
    """ if theme_name == "Clean Light" else ""}

    h1, h2, h3, h4, p, label {{
        color: {theme["text"]};
    }}

    [data-testid="stCaptionContainer"] p {{
        color: {theme["muted"]} !important;
    }}

    [data-testid="stTextInput"] input {{
        background: {theme["surface"]};
        color: {theme["text"]};
        border: 1px solid {theme["border"]};
        border-radius: 10px;
    }}

    [data-testid="stFileUploader"] section {{
        background: {theme["surface"]};
        border: 1px dashed {theme["border"]};
        border-radius: 12px;
    }}

    [data-testid="stRadio"] label {{
        color: {theme["text"]};
    }}

    .stButton button,
    .stDownloadButton button {{
        background: {theme["accent"]};
        color: {theme["button_text"]};
        border: 1px solid transparent;
        border-radius: 10px;
        font-weight: 600;
        min-height: 42px;
        transition: filter 0.15s ease;
    }}

    .stButton button:hover,
    .stDownloadButton button:hover {{
        filter: brightness(1.08);
        border: 1px solid {theme["accent"]};
    }}

    [data-testid="stMetric"] {{
        background: {theme["surface"]};
        border: 1px solid {theme["border"]};
        padding: 14px;
        border-radius: 12px;
    }}

    [data-testid="stImage"] {{
        overflow: hidden;
        border-radius: 10px;
    }}

    hr {{
        border-color: {theme["border"]};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Header
# --------------------------------------------------

if st.session_state.active_page == "About":

    st.caption("ABOUT · VECTORFORGE")
    st.title("Discover images by meaning.")

    st.markdown("""
    VectorForge is an AI-powered, local-first semantic
    image retrieval system that helps individuals and
    organizations discover images using natural language
    descriptions or visual references.

    Instead of manually browsing folders or remembering
    filenames, users can search for images by their
    visual and semantic content.
    """)

    st.divider()
    st.subheader("Real-world applications")

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("### 🛍️ E-commerce")
            st.write(
                "Discover relevant product photographs "
                "across large private image collections."
            )

        with st.container(border=True):
            st.markdown("### 🎨 Creative agencies")
            st.write(
                "Retrieve existing visual assets for "
                "design and advertising projects."
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 📷 Photography")
            st.write(
                "Find photographs using descriptions "
                "without remembering filenames."
            )

        with st.container(border=True):
            st.markdown("### 🏢 Enterprises")
            st.write(
                "Search private organizational image "
                "collections efficiently."
            )

    with col3:
        with st.container(border=True):
            st.markdown("### 📰 Media & journalism")
            st.write(
                "Discover relevant photographs from "
                "extensive digital archives."
            )

        with st.container(border=True):
            st.markdown("### 🖼️ Personal libraries")
            st.write(
                "Find personal photographs and memories "
                "through natural language search."
            )

    st.divider()
    st.subheader("Why VectorForge?")

    st.markdown("""
    - **Local-first retrieval:** Prioritizes locally indexed images.
    - **Privacy:** Local image search can run on your own machine.
    - **Offline capability:** Search indexed images without internet access.
    - **Semantic understanding:** Search by meaning rather than filenames.
    - **Efficient retrieval:** Uses HNSW vector indexing.
    - **Expandable library:** Download and automatically index external images.
    """)

    st.divider()
    st.subheader("Technology behind VectorForge")

    t1, t2, t3, t4 = st.columns(4)

    t1.metric("AI model", "CLIP")
    t2.metric("Dimensions", "512")
    t3.metric("Index", "HNSW")
    t4.metric("Engine", "C++")

    st.divider()
    st.subheader("Research & development")

    st.write(
        "VectorForge explores improvements in semantic "
        "image retrieval, scene understanding, relationship "
        "matching, relevance filtering and search efficiency."
    )

    st.caption(
        "Scene-aware retrieval and advanced hybrid ranking "
        "are currently under research and development."
    )

    st.divider()
    st.caption("VectorForge · Intelligent visual discovery")

    st.stop()


st.caption("AI · VECTOR SEARCH · CLIP")
st.title("Find images by meaning.")
st.write(
    "Discover similar images using natural language "
    "or a visual reference."
)
st.divider()


# Model and mapping
# --------------------------------------------------

@st.cache_resource
def load_model():
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        device="cpu",
    )
    model.eval()

    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    return model, preprocess, tokenizer


@st.cache_resource
def get_local_hybrid_engine():
    from local_hybrid_search import LocalHybridSearch
    return LocalHybridSearch()


@st.cache_resource
def get_collection():
    """Reuse one persistent VectorForge collection across Streamlit sessions."""
    DB_DIR.mkdir(parents=True, exist_ok=True)

    return vf.Collection(
        dim=512,
        metric="cosine",
        path=str(DB_DIR),
    )


@st.cache_data
def load_mapping():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT / "images").mkdir(parents=True, exist_ok=True)

    try:
        with MAPPING_FILE.open("x", encoding="utf-8") as file:
            json.dump({}, file)
    except FileExistsError:
        pass

    return json.loads(
        MAPPING_FILE.read_text(encoding="utf-8")
    )


def embed_text(text, model, tokenizer):
    tokens = tokenizer([text])

    with torch.no_grad():
        vector = model.encode_text(tokens)
        vector = vector / vector.norm(
            dim=-1,
            keepdim=True,
        )

    return vector.squeeze(0).numpy()


def embed_image(image, model, preprocess):
    image = image.convert("RGB")
    tensor = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        vector = model.encode_image(tensor)
        vector = vector / vector.norm(
            dim=-1,
            keepdim=True,
        )

    return vector.squeeze(0).numpy()


def generate_image_caption(image):
    """Reuse the shared BLIP model and persistent caption cache."""
    from visual_caption_cache import get_visual_caption_cache

    result = get_visual_caption_cache().get_caption(image)

    return result["caption"]


def get_image_path(key):
    if key.startswith(("coco/", "visual_genome/")):
        dataset, filename = key.split("/", 1)
        return PROJECT / "datasets" / dataset / "images" / filename

    return PROJECT / "images" / key


# --------------------------------------------------
# Premium results grid
# --------------------------------------------------

def prepare_grouped_results(results, mapping, db, limit):
    from result_grouping import group_local_results

    try:
        with st.spinner("Grouping related image variants..."):
            groups = group_local_results(
                results,
                mapping,
                limit=limit,
                db=db,
            )

        return groups

    except Exception as exc:
        st.warning(
            f"Image grouping unavailable: {exc}"
        )

        id_to_key = {
            int(image_id): key
            for key, image_id in mapping.items()
        }

        groups = []

        for result in results:
            image_id = int(result[0])
            key = id_to_key.get(image_id)

            if key is None:
                continue

            if not get_image_path(key).is_file():
                continue

            groups.append({
                "representative": {
                    "image_id": image_id,
                    "image_key": key,
                    "distance": float(result[1]),
                },
                "variants": [],
            })

            if len(groups) >= limit:
                break

        return groups


def show_results(results, mapping):
    local_groups = st.session_state.get("local_groups", [])

    variants_by_id = {
        int(group["representative"]["image_id"]):
        group["variants"]
        for group in local_groups
    }
    id_to_key = {
        int(image_id): key
        for key, image_id in mapping.items()
    }

    visible_results = []

    for result in results:
        image_id = int(result[0])
        distance = float(result[1])
        key = id_to_key.get(image_id)

        if key is None:
            continue

        image_path = get_image_path(key)

        if image_path.is_file():
            visible_results.append(
                (image_id, image_path, distance)
            )

    if not visible_results:
        st.info(
            "No displayable local images found. "
            "Try another query."
        )
        return

    st.markdown(
        f"### Search results"
        f" <span style='color:{theme['muted']};"
        f"font-size:15px'>({len(visible_results)} images)</span>",
        unsafe_allow_html=True,
    )

    st.caption(
        "Ranked by vector similarity · Lower cosine distance "
        "means a closer match."
    )

    columns_per_row = 4

    for start_index in range(
        0,
        len(visible_results),
        columns_per_row,
    ):
        row_results = visible_results[
            start_index:start_index + columns_per_row
        ]
        columns = st.columns(columns_per_row)

        for offset, item in enumerate(row_results):
            image_id, image_path, distance = item
            rank = start_index + offset + 1

            with columns[offset]:
                with st.container(
                    border=True,
                    key=f"result_card_{image_id}",
                ):
                    st.markdown(
                        f"<div style='color:{theme['accent']};"
                        f"font-size:12px;font-weight:700;"
                        f"letter-spacing:1px;margin-bottom:8px'>"
                        f"RESULT #{rank:02d}</div>",
                        unsafe_allow_html=True,
                    )

                    st.image(
                        str(image_path),
                        width="stretch",
                    )

                    st.markdown(
                        f"**{image_path.name}**"
                    )

                    st.markdown(
                        f"<div style='color:{theme['muted']};"
                        f"font-size:13px;margin:8px 0 12px 0'>"
                        f"Cosine distance: "
                        f"<strong style='color:{theme['text']}'>"
                        f"{distance:.4f}</strong></div>",
                        unsafe_allow_html=True,
                    )

                    mime_type, _ = mimetypes.guess_type(
                        str(image_path)
                    )
                    mime_type = (
                        mime_type or "application/octet-stream"
                    )

                    st.download_button(
                        label="⬇ Download Image",
                        data=image_path.read_bytes(),
                        file_name=image_path.name,
                        mime=mime_type,
                        key=f"download_{image_id}",
                        use_container_width=True,
                    )

                    variants = variants_by_id.get(image_id, [])

                    if variants:
                        with st.expander(
                            f"View {len(variants)} related variant(s)"
                        ):
                            st.caption(
                                "Related versions of this photograph. "
                                "All original files are preserved."
                            )

                            for variant in variants:
                                variant_id = variant["image_id"]

                                variant_path = get_image_path(
                                    variant["image_key"]
                                )

                                if not variant_path.is_file():
                                    continue

                                relationship = variant.get(
                                    "relationship", "related"
                                )

                                relationship_label = {
                                    "minor_crop": "Cropped variant",
                                    "full_duplicate_candidate":
                                        "Similar version",
                                }.get(
                                    relationship,
                                    "Related variant",
                                )

                                st.image(
                                    str(variant_path),
                                    width="stretch",
                                )

                                st.caption(relationship_label)

                                st.caption(
                                    f"Cosine distance: "
                                    f"{variant['distance']:.4f}"
                                )

                                variant_mime, _ = (
                                    mimetypes.guess_type(
                                        str(variant_path)
                                    )
                                )

                                st.download_button(
                                    label="Download variant",
                                    data=variant_path.read_bytes(),
                                    file_name=variant_path.name,
                                    mime=variant_mime or
                                        "application/octet-stream",
                                    key=f"variant_download_{image_id}_{variant_id}",
                                    use_container_width=True,
                                )



# Initialize app
# --------------------------------------------------

@st.cache_resource
def initialize_nlp_resources():
    import nltk
    from nltk.corpus import wordnet

    try:
        wordnet.ensure_loaded()
    except LookupError:
        if not nltk.download("wordnet", quiet=True):
            raise RuntimeError("WordNet download failed")
        wordnet.ensure_loaded()

    return True


try:
    initialize_nlp_resources()
    mapping = load_mapping()
    model, preprocess, tokenizer = load_model()

except Exception as exc:
    st.error(
        f"Could not initialize VectorForge: {exc}"
    )
    st.stop()


# --------------------------------------------------
# Sidebar settings
# --------------------------------------------------

with st.sidebar:
    st.divider()
    st.markdown(
        "### Demo library" if PUBLIC_DEMO else "### Your library"
    )

    if PUBLIC_DEMO:
        st.caption(
            "Public demo: library importing is disabled. "
            "Image downloads remain available."
        )

    st.metric(
        "Indexed images",
        len(mapping),
    )

    result_count = st.slider(
        "Results to display",
        min_value=1,
        max_value=20,
        value=8,
    )

    st.caption(
        "Lower cosine distance = closer match."
    )


# --------------------------------------------------
# Search controls
# --------------------------------------------------

if "search_results" not in st.session_state:
    st.session_state.search_results = None

if "search_label" not in st.session_state:
    st.session_state.search_label = ""

if "external_results" not in st.session_state:
    st.session_state.external_results = None

if "external_query" not in st.session_state:
    st.session_state.external_query = ""

def clear_results_on_query_change():
    """Clear old results as soon as the text query changes."""
    st.session_state.local_search_status = "not_started"
    st.session_state.external_search_status = "not_started"
    st.session_state.external_provider_errors = {}
    st.session_state.search_results = None
    st.session_state.search_label = ""
    st.session_state.external_results = None
    st.session_state.external_query = ""
    st.session_state.local_groups = []
    st.session_state.local_hybrid_report = None

    st.session_state.pop("external_download_success", None)
    st.session_state.pop("external_history_warning", None)
    st.session_state.pop("query_analysis", None)


@st.cache_resource(show_spinner=False)
def load_intelligent_query_engine():
    from intelligent_query_engine import (
        get_intelligent_query_engine
    )

    return get_intelligent_query_engine()


def prepare_intelligent_query(query, bypass=False):

    original = query.strip()

    fallback = {
        "original_query": original,
        "effective_query": original,
        "status": "unchanged",
        "method": "none",
        "changes": [],
        "suggestions": [],
        "processing_ms": 0.0,
        "requires_confirmation": False,
        "retrieval_allowed": bool(original),
    }

    if bypass:
        fallback["method"] = "user_override"

        # Preserve correction choices without
        # changing the user's requested query.
        try:
            engine = load_intelligent_query_engine()
            previous = engine.process(original)

            # Explicit selection must not bypass detected
            # spelling or spacing errors.
            lexical_methods = {
                "spelling",
                "contextual_spelling",
                "safe_segmentation",
                "segmentation",
                "joint",
            }

            lexical_error = (
                previous.get("method") in lexical_methods
                and previous.get("status") in {
                    "corrected", "suggestion"
                }
            ) or any(
                item.get("type") in {
                    "spelling", "joint_correction"
                }
                for item in previous.get("suggestions", [])
            )

            if lexical_error:
                fallback["retrieval_allowed"] = False
                fallback["method"] = "invalid_original"

            suggestions = list(
                previous.get("suggestions") or []
            )

            corrected = previous.get(
                "effective_query", original
            )

            if corrected != original:

                if not any(
                    item.get("query") == corrected
                    for item in suggestions
                ):
                    suggestions.insert(
                        0,
                        {"query": corrected},
                    )

            fallback["suggestions"] = suggestions[:3]

        except Exception as exc:

            print(
                "OVERRIDE SUGGESTIONS UNAVAILABLE:",
                exc,
                flush=True,
            )

        return fallback

    try:
        engine = load_intelligent_query_engine()
        from query_confirmation import (
            apply_query_confirmation,
        )

        return apply_query_confirmation(
            engine.process(original)
        )

    except Exception as exc:

        print(
            f"QUERY UNDERSTANDING FALLBACK: {exc}",
            flush=True,
        )

        fallback["method"] = "fallback"
        fallback["retrieval_allowed"] = False

        return fallback


search_controls = st.container()
results_placeholder = st.empty()

results_placeholder.empty()

with search_controls:
    mode = st.radio(
        "Search method",
        ["Text Search", "Image Search"],
        horizontal=True,
        on_change=clear_results_on_query_change,
    )

    if mode == "Text Search":
        st.markdown(
            "### Describe what you're looking for"
        )

        query = st.text_input(
            "Text query",
            placeholder="e.g. a cat sitting on a sofa",
            label_visibility="collapsed",
            key="text_query",
            on_change=clear_results_on_query_change,
        )

        st.caption(
            "Examples: a cat · a red car · a dog in a park"
        )


        if st.button(
            "⌕ Search images",
            type="primary",
        ):
            results_placeholder.empty()
            clear_results_on_query_change()
            st.session_state["_pending_text_search"] = {
                "query": query.strip(),
                "bypass": False,
            }
            st.rerun()

        if "_pending_text_search" in st.session_state:
            pending = st.session_state.pop(
                "_pending_text_search"
            )

            if isinstance(pending, dict):
                query = pending["query"]
                bypass_correction = pending.get("bypass", False)
            else:
                query = str(pending)
                bypass_correction = False

            if not query.strip():
                st.warning("Enter a description first.")

            else:
                clear_results_on_query_change()

                analysis = prepare_intelligent_query(
                    query,
                    bypass=bypass_correction,
                )

                st.session_state.query_analysis = analysis

                query = analysis["effective_query"]

                print(
                    "QUERY UNDERSTANDING:",
                    {
                        "original": analysis["original_query"],
                        "effective": query,
                        "status": analysis["status"],
                        "method": analysis["method"],
                        "processing_ms": analysis["processing_ms"],
                        "requires_confirmation": analysis.get(
                            "requires_confirmation", False
                        ),
                        "retrieval_allowed": analysis.get(
                            "retrieval_allowed", False
                        ),
                    },
                    flush=True,
                )

                awaiting_confirmation = bool(
                    analysis.get("requires_confirmation")
                )

                if awaiting_confirmation:
                    print(
                        "QUERY CONFIRMATION REQUIRED:",
                        query,
                        flush=True,
                    )
                elif not analysis.get("retrieval_allowed", False):

                    print(
                        "QUERY RETRIEVAL BLOCKED:",
                        query,
                        flush=True,
                    )

                else:
                    prefetched_pages = start_external_prefetch(query)

                    try:
                        with st.spinner("Preparing your search..."):
                            vector = embed_text(
                                query.strip(),
                                model,
                                tokenizer,
                            )
                    except Exception as exc:
                        st.error(f"Could not prepare search: {exc}")
                    else:
                        local_error = None
                        local_groups = []
                        db = None

                        st.session_state.local_hybrid_report = None

                        try:
                            with st.spinner(
                                "Searching and verifying local images..."
                            ):
                                db = get_collection()

                                hybrid_engine = get_local_hybrid_engine()

                                hybrid_report = hybrid_engine.search(
                                    query=query.strip(),
                                    vector=vector,
                                    db=db,
                                    mapping=mapping,
                                    target=result_count,
                                    max_candidates=40,
                                    batch_size=2,
                                    threshold=0.35,
                                    clip_model=model,
                                    clip_tokenizer=tokenizer,
                                )

                                print(
                                    "LOCAL VISUAL VERIFICATION:",
                                    {
                                        key: hybrid_report.get(key)
                                        for key in (
                                            "visual_verification_enabled",
                                            "retrieved_candidates",
                                            "verified_candidates",
                                            "visual_checked",
                                            "visual_rejected",
                                            "visual_errors",
                                            "visual_detector_calls",
                                            "stored_vector_reads",
                                            "returned_results",
                                            "total_seconds",
                                        )
                                    },
                                    flush=True,
                                )

                                local_groups = hybrid_report["groups"]

                                st.session_state.local_hybrid_report = (
                                    hybrid_report
                                )

                        except Exception as exc:
                            local_error = exc

                            st.warning(
                                f"Local hybrid search failed: {exc}"
                            )

                        report = st.session_state.get("local_hybrid_report") or {}
                        st.session_state.local_search_status = (
                            "failed" if local_error is not None
                            else "partial" if (
                                report.get("visual_errors", 0)
                                or report.get("skipped_images")
                            )
                            else "completed"
                        )
                        st.session_state.external_search_status = "skipped"
                        st.session_state.local_groups = local_groups

                        st.session_state.search_results = [
                            (
                                group["representative"]["image_id"],
                                group["representative"]["distance"],
                            )
                            for group in local_groups
                        ]
                        st.session_state.search_label = (
                            f"Local matches: {query.strip()}"
                        )


                        # Fill remaining slots using all configured providers.
                        remaining_slots = max(
                            0, result_count - len(local_groups)
                        )

                        if remaining_slots > 0:
                            try:
                                with st.spinner(
                                    "Finding additional images across external sources..."
                                ):
                                    external_report = search_external_adaptively(
                                        query.strip(),
                                        vector,
                                        model,
                                        preprocess,
                                        limit=remaining_slots,
                                        verify_query=query.strip(),
                                        prefetched_pages=prefetched_pages,
                                    )

                                    st.session_state.external_results = (
                                        external_report["results"]
                                    )
                                    st.session_state.external_search_status = (
                                        external_report.get("search_status", "partial")
                                    )
                                    st.session_state.external_provider_errors = (
                                        external_report.get("provider_errors", {})
                                    )
                                    st.session_state.external_query = query.strip()

                                    for provider, error in external_report[
                                        "provider_errors"
                                    ].items():
                                        print(
                                            f"EXTERNAL PROVIDER | {provider}: {error}",
                                            flush=True,
                                        )

                            except Exception as exc:
                                st.session_state.external_search_status = "failed"
                                st.warning(f"External image search failed: {exc}")

                        if local_error is not None:
                            st.caption(
                                "Your local image library is unavailable here; "
                                "showing external results where available."
                            )

    else:
        st.markdown("### Find visually similar images")
        st.caption(
            "Upload a reference image. VectorForge will caption it, search "
            "your local collection, and automatically discover related images online."
        )
        uploaded_file = st.file_uploader(
            "Choose a reference image",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_reference_upload",
        )
        from clipboard_input import clipboard_image
        import io

        st.caption("Or paste a copied image or screenshot below.")

        pasted = None

        try:
            pasted = clipboard_image(
                key="vectorforge_clipboard_reference"
            )
        except Exception as exc:
            st.warning(f"Could not read clipboard image: {exc}")

        file_bytes = (
            uploaded_file.getvalue()
            if uploaded_file is not None
            else None
        )

        file_hash = (
            hashlib.sha256(file_bytes).hexdigest()
            if file_bytes is not None
            else None
        )

        previous_hash = st.session_state.get(
            "_clipboard_last_upload_hash"
        )

        if file_hash != previous_hash:
            st.session_state["_clipboard_last_upload_hash"] = file_hash
            st.session_state["_active_reference_bytes"] = file_bytes

        if pasted is not None:
            paste_id = pasted.get("timestamp")

            if paste_id != st.session_state.get("_last_clipboard_paste"):
                st.session_state["_last_clipboard_paste"] = paste_id
                st.session_state["_active_reference_bytes"] = pasted["bytes"]

        if st.button("Clear reference image", key="clear_reference_image"):
            st.session_state["_active_reference_bytes"] = None
            st.session_state["_automatic_image_caption"] = ""
            st.session_state["captioned_image_hash"] = None
            clear_results_on_query_change()

        reference_bytes = st.session_state.get(
            "_active_reference_bytes"
        )

        if reference_bytes is not None:
            try:
                uploaded_bytes = reference_bytes
                uploaded_image = Image.open(
                    io.BytesIO(uploaded_bytes)
                ).convert("RGB")
                image_fingerprint = hashlib.sha256(uploaded_bytes).hexdigest()
                st.image(uploaded_image, caption="Your reference image", width=280)

                if st.session_state.get("captioned_image_hash") != image_fingerprint:
                    st.session_state["captioned_image_hash"] = image_fingerprint
                    st.session_state["image_online_query"] = ""
                    st.session_state["_automatic_image_caption"] = ""
                    try:
                        with st.spinner("Generating an image description..."):
                            generated_caption = generate_image_caption(uploaded_image)
                        st.session_state["image_online_query"] = generated_caption
                        st.session_state["_automatic_image_caption"] = generated_caption
                        st.session_state["caption_generation_error"] = ""
                    except Exception as exc:
                        st.session_state["caption_generation_error"] = str(exc)

                if st.session_state.get("caption_generation_error"):
                    st.info(
                        "Automatic captioning is unavailable right now. "
                        "You can still enter a description for online discovery."
                    )

                online_query = st.text_input(
                    "Image description (optional)",
                    placeholder="Leave blank for automatic online discovery",
                    help=(
                        "VectorForge generates this caption automatically. "
                        "You can edit it to guide local verification and online discovery."
                    ),
                    key="image_online_query",
                )

                enhanced_recognition = st.checkbox(
                    "Enhanced image recognition",
                    value=False,
                    key="enhanced_image_recognition",
                    help=(
                        "Use Florence-2 to refine image recognition. "
                        "Uncached recognition may take several extra seconds."
                    ),
                )

                if st.button("⌕ Find similar images", type="primary"):
                    results_placeholder.empty()
                    clear_results_on_query_change()
                    st.session_state["_pending_image_search"] = image_fingerprint
                    st.rerun()

                if st.session_state.pop(
                    "_pending_image_search", None
                ) == image_fingerprint:
                    clear_results_on_query_change()

                    automatic_caption = st.session_state.get(
                        "_automatic_image_caption", ""
                    ).strip()

                    manual_description = bool(
                        online_query.strip()
                        and online_query.strip() != automatic_caption
                    )

                    alternate_caption = None

                    discovery_query = (
                        online_query.strip()
                        or st.session_state.get(
                            "_automatic_image_caption", ""
                        ).strip()
                    )

                    if not discovery_query:
                        try:
                            discovery_query = generate_image_caption(
                                uploaded_image
                            ).strip()

                            st.session_state[
                                "_automatic_image_caption"
                            ] = discovery_query

                        except Exception as exc:
                            print(
                                "AUTO DISCOVERY CAPTION ERROR:",
                                str(exc),
                                flush=True,
                            )

                    if (
                        enhanced_recognition
                        and not manual_description
                        and discovery_query
                    ):
                        try:
                            from adaptive_image_caption import (
                                generate_adaptive_caption,
                            )
                            from caption_reconciliation import (
                                reconcile_captions,
                            )

                            with st.spinner(
                                "Refining image recognition..."
                            ):
                                recognition = generate_adaptive_caption(
                                    uploaded_image,
                                    refine=True,
                                )

                                reconciliation = reconcile_captions(
                                    embed_image(
                                        uploaded_image,
                                        model,
                                        preprocess,
                                    ),
                                    recognition["primary_caption"],
                                    recognition["refined_caption"],
                                    lambda text: embed_text(
                                        text,
                                        model,
                                        tokenizer,
                                    ),
                                )

                                discovery_query = reconciliation["caption"]

                                alternate_caption = reconciliation[
                                    "alternate_caption"
                                ]

                                print(
                                    "ADAPTIVE RECOGNITION:",
                                    reconciliation,
                                    flush=True,
                                )

                                if recognition["refinement_error"]:
                                    print(
                                        "REFINEMENT FALLBACK:",
                                        recognition["refinement_error"],
                                        flush=True,
                                    )

                        except Exception as exc:
                            print(
                                "ADAPTIVE RECOGNITION FALLBACK:",
                                str(exc),
                                flush=True,
                            )

                    print(
                        "IMAGE DISCOVERY QUERY:",
                        {
                            "query": discovery_query,
                            "manual_description": manual_description,
                        },
                        flush=True,
                    )

                    prefetched_pages = (
                        start_external_prefetch(discovery_query)
                        if discovery_query
                        else None
                    )

                    local_error = None
                    local_groups = []
                    vector = None
                    db = None
                    caption_query = discovery_query.strip()
                    semantic_vector = None

                    st.session_state.local_hybrid_report = None

                    try:
                        with st.spinner(
                            "Searching and verifying similar images..."
                        ):
                            vector = embed_image(
                                uploaded_image, model, preprocess
                            )

                            db = get_collection()

                            if caption_query:
                                semantic_vector = embed_text(
                                    caption_query,
                                    model,
                                    tokenizer,
                                )

                                hybrid_report = (
                                    get_local_hybrid_engine().search(
                                        query=caption_query,
                                        vector=vector,
                                        db=db,
                                        mapping=mapping,
                                        target=result_count,
                                        max_candidates=40,
                                        batch_size=2,
                                        threshold=0.35,
                                        clip_model=model,
                                        clip_tokenizer=tokenizer,
                                        semantic_vector=semantic_vector,
                                        visual_weight=0.60,
                                    )
                                )

                                local_groups = hybrid_report["groups"]

                                st.session_state.local_hybrid_report = (
                                    hybrid_report
                                )

                                print(
                                    "IMAGE HYBRID SEARCH:",
                                    {
                                        key: hybrid_report.get(key)
                                        for key in (
                                            "retrieved_candidates",
                                            "verified_candidates",
                                            "visual_checked",
                                            "visual_rejected",
                                            "returned_results",
                                            "total_seconds",
                                        )
                                    },
                                    flush=True,
                                )

                            else:
                                results = db.search(
                                    vector,
                                    k=min(
                                        len(mapping),
                                        result_count * 2,
                                    ),
                                ) if mapping else []

                                from local_hybrid_search import (
                                    DEFAULT_VISUAL_FLOOR,
                                )

                                id_to_key = {
                                    int(value): key
                                    for key, value in mapping.items()
                                }

                                print(
                                    "===== RAW VISUAL MATCHES =====",
                                    flush=True,
                                )

                                for item in results:
                                    print({
                                        "image_id": int(item[0]),
                                        "image": id_to_key.get(
                                            int(item[0])
                                        ),
                                        "distance": round(
                                            float(item[1]), 6
                                        ),
                                        "similarity": round(
                                            1.0 - float(item[1]), 6
                                        ),
                                    }, flush=True)


                                results = [
                                    item for item in results
                                    if 0.0 <= float(item[1])
                                    <= 1.0 - DEFAULT_VISUAL_FLOOR
                                ]

                                local_groups = prepare_grouped_results(
                                    results,
                                    mapping,
                                    db,
                                    limit=result_count,
                                )

                                st.info(
                                    "Using visual similarity only. "
                                    "Online discovery uses an automatic image caption when available."
                                )

                    except Exception as exc:
                        local_error = exc

                    report = st.session_state.get("local_hybrid_report") or {}
                    st.session_state.local_search_status = (
                        "failed" if local_error is not None
                        else "partial" if (
                            report.get("visual_errors", 0)
                            or report.get("skipped_images")
                        )
                        else "completed"
                    )
                    st.session_state.external_search_status = "skipped"
                    st.session_state.local_groups = local_groups

                    st.session_state.search_results = [
                        (
                            group["representative"]["image_id"],
                            group["representative"]["distance"],
                        )
                        for group in local_groups
                    ]

                    remaining_slots = max(
                        0, result_count - len(local_groups)
                    )
                    st.session_state.search_label = (
                        "Verified visual and semantic matches"
                        if caption_query
                        else "Visually similar images in your library"
                    )


                    # Prioritize verified local groups.
                    # Fill remaining slots with verified external results.
                    if (
                        remaining_slots > 0
                        and discovery_query
                        and vector is not None
                    ):
                        try:
                            with st.spinner(
                                "Searching Wikimedia and Openverse for related images..."
                            ):
                                from image_discovery_query import (
                                    build_discovery_queries,
                                )

                                discovery_variants = None

                                if not manual_description:
                                    candidates = [discovery_query]

                                    try:
                                        from image_subject_extractor import (
                                            extract_subject_queries,
                                        )

                                        subject_queries = (
                                            extract_subject_queries(
                                                discovery_query
                                            )
                                        )

                                        candidates.extend(subject_queries)

                                        print(
                                            "IMAGE SUBJECT QUERIES:",
                                            subject_queries,
                                            flush=True,
                                        )

                                    except Exception as exc:
                                        print(
                                            "SUBJECT EXTRACTION FALLBACK:",
                                            str(exc),
                                            flush=True,
                                        )

                                    if alternate_caption:
                                        candidates.append(alternate_caption)

                                    candidates.extend(
                                        build_discovery_queries(
                                            discovery_query
                                        )
                                    )

                                    if alternate_caption:
                                        candidates.extend(
                                            build_discovery_queries(
                                                alternate_caption
                                            )
                                        )

                                    from caption_reconciliation import (
                                        normalize_caption,
                                    )

                                    discovery_variants = []
                                    seen_queries = set()

                                    for candidate in candidates:
                                        key = normalize_caption(candidate)

                                        if not key or key in seen_queries:
                                            continue

                                        seen_queries.add(key)
                                        discovery_variants.append(candidate)

                                        if len(discovery_variants) >= 4:
                                            break

                                print(
                                    "IMAGE DISCOVERY VARIANTS:",
                                    discovery_variants,
                                    flush=True,
                                )

                                external_report = search_external_adaptively(
                                    discovery_query,
                                    vector,
                                    model,
                                    preprocess,
                                    limit=remaining_slots,
                                    verify_query=discovery_query,
                                    prefetched_pages=prefetched_pages,
                                    query_variants=discovery_variants,
                                    semantic_vector=(
                                        semantic_vector
                                        if semantic_vector is not None
                                        else embed_text(
                                            discovery_query,
                                            model,
                                            tokenizer,
                                        )
                                    ),
                                )

                                st.session_state.external_results = (
                                    external_report["results"]
                                )
                                st.session_state.external_search_status = (
                                    external_report.get("search_status", "partial")
                                )
                                st.session_state.external_provider_errors = (
                                    external_report.get("provider_errors", {})
                                )
                                st.session_state.external_query = discovery_query

                                for provider, error in external_report[
                                    "provider_errors"
                                ].items():
                                    print(
                                        f"EXTERNAL PROVIDER | {provider}: {error}",
                                        flush=True,
                                    )

                        except Exception as exc:
                            st.session_state.external_search_status = "failed"
                            st.warning(f"External image search failed: {exc}")
                    elif remaining_slots == 0:
                        pass
                    elif not discovery_query:
                        st.session_state.external_search_status = "failed"
                        st.info(
                            "Automatic online discovery is temporarily "
                            "unavailable. Local visual results remain "
                            "available. You may retry or add a description."
                        )
                    else:
                        st.warning(
                            "External results could not be ranked because "
                            "the reference image embedding failed."
                        )
                    if local_error is not None:
                        st.warning(f"Local image search failed: {local_error}")
            except Exception as exc:
                st.error(f"Could not process image: {exc}")

with results_placeholder.container():

    analysis = st.session_state.get("query_analysis")

    if analysis:

        original = analysis["original_query"]
        effective = analysis["effective_query"]

        if original != effective:

            st.success(
                f"Showing results for: {effective}"
            )

            if st.button(
                f"Search instead for: {original}",
                key="query_original_override",
            ):

                clear_results_on_query_change()

                st.session_state["_pending_text_search"] = {
                    "query": original,
                    "bypass": True,
                }

                st.rerun()

        elif analysis["method"] == "invalid_original":

            st.info(
                "No matching images found for the original "
                "query. Please select a corrected suggestion."
            )

        elif analysis["method"] == "user_override":

            st.caption(
                f"Searching exactly as requested: {effective}"
            )

        elif analysis["method"] == "fallback":

            st.caption(
                "Query assistance is temporarily unavailable. "
                "Please retry your search."
            )

        suggestions = analysis.get("suggestions", [])

        if suggestions:

            st.markdown("**Did you mean:**")

            for index, suggestion in enumerate(suggestions):

                suggested_query = suggestion["query"]

                if st.button(
                    suggested_query,
                    key=f"query_suggestion_{index}",
                ):

                    clear_results_on_query_change()

                    st.session_state["_pending_text_search"] = {
                        "query": suggested_query,
                        "bypass": True,
                    }

                    st.rerun()

        if (
            analysis["status"] == "suggestion"
            and suggestions
        ):

            if st.button(
                f"Search original query: {original}",
                key="query_confirm_original",
            ):

                clear_results_on_query_change()

                st.session_state["_pending_text_search"] = {
                    "query": original,
                    "bypass": True,
                }

                st.rerun()

            st.info(
                "Select a suggestion or continue with "
                "your original query to view images."
            )

    local_results = st.session_state.get("search_results")
    external_results = st.session_state.get("external_results")

    local_status = st.session_state.get(
        "local_search_status", "not_started"
    )
    external_status = st.session_state.get(
        "external_search_status", "not_started"
    )

    search_completed = (
        local_results is not None
        or external_results is not None
    )

    if search_completed:

        incomplete = (
            local_status in ("failed", "partial")
            or external_status in ("failed", "partial")
        )

        if local_status == "failed":
            st.warning("Local image search could not complete.")
        elif local_status == "partial":
            st.warning("Some local images could not be evaluated.")

        if external_status in ("failed", "partial"):
            print(
                "EXTERNAL PROVIDER STATUS:",
                external_status,
                flush=True,
            )

        if not local_results and not external_results:

            if incomplete:
                st.info(
                    "No verified matches are available from this "
                    "incomplete search. Please retry."
                )

            elif external_status == "completed":
                st.info(
                    "No relevant images found among the evaluated "
                    "local and online candidates. Try a different "
                    "query or refine your description."
                )

            elif local_status == "completed":
                st.info(
                    "No relevant local images found. "
                    "Online search was not performed. "
                    "Try another query or reference image."
                )

    if local_results:
        st.markdown(
            f"#### {st.session_state.search_label}"
        )
        show_results(local_results, mapping)

    if external_results:
        st.caption(
            f"External search query: {st.session_state.external_query}"
        )
        show_external_results(external_results)

# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "VECTORFORGE  /  CLIP embeddings  /  "
    "Vector similarity search"
)
