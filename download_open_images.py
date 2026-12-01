import argparse
import base64
import hashlib
import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image


PROJECT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = (
    PROJECT / "datasets/open_images/manifests/"
    "open_images_v7_validation_pilot.jsonl"
)
DEFAULT_OUTPUT = PROJECT / "datasets/open_images/images"
DEFAULT_STATUS = (
    PROJECT / "datasets/open_images/manifests/download_status.jsonl"
)

ALLOWED_LICENSE = "https://creativecommons.org/licenses/by/2.0/"
ALLOWED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "MPO": ".mpo",
}
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
MAX_IMAGE_PIXELS = 100_000_000


def load_manifest(path):
    records = []
    seen = set()

    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on manifest line {line_number}"
                ) from exc

            image_id = record.get("image_id")
            if not isinstance(image_id, str) or not image_id:
                raise ValueError(
                    f"Missing image_id on manifest line {line_number}"
                )
            if image_id in seen:
                raise ValueError(f"Duplicate image ID: {image_id}")
            seen.add(image_id)

            parsed = urlparse(record.get("original_url", ""))
            if parsed.scheme != "https" or not parsed.netloc:
                raise ValueError(f"Invalid original URL: {image_id}")

            if record.get("license") != ALLOWED_LICENSE:
                raise ValueError(f"Unapproved licence: {image_id}")

            try:
                expected_size = int(record["original_size_bytes"])
                expected_md5 = record["original_md5"]
                decoded_md5 = base64.b64decode(
                    expected_md5, validate=True
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid checksum metadata: {image_id}"
                ) from exc

            if expected_size <= 0 or len(decoded_md5) != 16:
                raise ValueError(f"Invalid size or MD5: {image_id}")

            records.append(record)

    return records


def _retry_after_seconds(value):
    if not value:
        return None

    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass

    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(
            0.0,
            (retry_at - datetime.now(timezone.utc)).total_seconds(),
        )
    except (TypeError, ValueError, OverflowError):
        return None


def _validate_existing(path, record):
    try:
        digest = hashlib.md5()
        size = 0

        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)

        expected = base64.b64decode(record["original_md5"], validate=True)
        if size != int(record["original_size_bytes"]):
            return False
        if digest.digest() != expected:
            return False

        with Image.open(path) as image:
            image_format = image.format
            image.verify()

        with Image.open(path) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                return False
            if width * height > MAX_IMAGE_PIXELS:
                return False
            image.load()

        return image_format in ALLOWED_FORMATS
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def _existing_image(output_dir, record):
    image_id = record["image_id"]

    for suffix in ALLOWED_FORMATS.values():
        candidate = output_dir / f"{image_id}{suffix}"
        if candidate.exists():
            if _validate_existing(candidate, record):
                return candidate
            candidate.unlink()

    return None


def _download_once(record, output_dir, session, timeout, max_bytes):
    image_id = record["image_id"]
    expected_size = int(record["original_size_bytes"])
    expected_md5 = base64.b64decode(
        record["original_md5"], validate=True
    )

    if expected_size > max_bytes:
        raise ValueError(
            f"Image exceeds configured size limit: {expected_size}"
        )

    response = session.get(
        record["original_url"],
        timeout=timeout,
        stream=True,
    )

    with response:
        if response.status_code in RETRYABLE_STATUS_CODES:
            error = requests.HTTPError(
                f"Retryable HTTP status {response.status_code}",
                response=response,
            )
            raise error

        response.raise_for_status()

        digest = hashlib.md5()
        received = 0
        output_dir.mkdir(parents=True, exist_ok=True)

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=output_dir,
                prefix=f".{image_id}.",
                suffix=".part",
                delete=False,
            ) as temp:
                temp_path = Path(temp.name)

                for chunk in response.iter_content(1024 * 1024):
                    if not chunk:
                        continue

                    received += len(chunk)
                    if received > max_bytes or received > expected_size:
                        raise ValueError("Downloaded image exceeds expected size")

                    digest.update(chunk)
                    temp.write(chunk)

                temp.flush()
                os.fsync(temp.fileno())

            if received != expected_size:
                raise ValueError(
                    f"Size mismatch: expected {expected_size}, got {received}"
                )

            if digest.digest() != expected_md5:
                raise ValueError("Original MD5 checksum mismatch")

            with Image.open(temp_path) as image:
                image_format = image.format
                image.verify()

            if image_format not in ALLOWED_FORMATS:
                raise ValueError(
                    f"Unsupported image format: {image_format}"
                )

            with Image.open(temp_path) as image:
                width, height = image.size
                if width <= 0 or height <= 0:
                    raise ValueError("Invalid image dimensions")
                if width * height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds pixel safety limit")
                image.load()

            destination = output_dir / (
                f"{image_id}{ALLOWED_FORMATS[image_format]}"
            )

            os.replace(temp_path, destination)
            temp_path = None

            return {
                "path": str(destination),
                "bytes": received,
                "format": image_format,
                "width": width,
                "height": height,
            }

        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def download_one(
    record,
    output_dir,
    session,
    max_attempts=5,
    timeout=(15, 90),
    max_bytes=30 * 1024 * 1024,
    base_delay=2.0,
    sleep_fn=time.sleep,
    jitter_fn=random.uniform,
    throttled_hosts=None,
):
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = _existing_image(output_dir, record)
    if existing:
        return {
            "image_id": record["image_id"],
            "status": "already_present",
            "attempts": 0,
            "path": str(existing),
        }

    host = urlparse(record["original_url"]).hostname
    if throttled_hosts is not None and host in throttled_hosts:
        return {
            "image_id": record["image_id"],
            "status": "deferred",
            "attempts": 0,
            "host": host,
            "error": "Host was rate-limited earlier in this batch",
        }

    last_error = None
    deferred = False

    for attempt in range(1, max_attempts + 1):
        try:
            result = _download_once(
                record, output_dir, session, timeout, max_bytes
            )
            return {
                "image_id": record["image_id"],
                "status": "downloaded",
                "attempts": attempt,
                **result,
            }

        except requests.HTTPError as exc:
            last_error = exc
            response = exc.response
            status = response.status_code if response is not None else None

            if status == 429:
                if throttled_hosts is not None and host:
                    throttled_hosts.add(host)
                deferred = True
                break

            if status not in RETRYABLE_STATUS_CODES:
                break

            retry_after = _retry_after_seconds(
                response.headers.get("Retry-After")
                if response is not None else None
            )

        except (requests.RequestException, OSError) as exc:
            last_error = exc
            retry_after = None

        except (ValueError, Image.DecompressionBombError) as exc:
            last_error = exc
            break

        if attempt < max_attempts:
            exponential = base_delay * (2 ** (attempt - 1))
            delay = (
                retry_after
                if retry_after is not None
                else exponential + jitter_fn(0.0, base_delay)
            )
            sleep_fn(delay)

    return {
        "image_id": record["image_id"],
        "status": "deferred" if deferred else "failed",
        "attempts": min(max_attempts, attempt),
        "host": host if deferred else None,
        "error": f"{type(last_error).__name__}: {last_error}",
    }


def append_status(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()


def run_downloads(
    records,
    output_dir,
    status_path,
    delay=2.0,
    max_attempts=5,
    session=None,
):
    owns_session = session is None
    if session is None:
        session = requests.Session()
        session.headers.update({
            "User-Agent": "VectorForge-OpenImages-Research/1.0"
        })

    results = []
    throttled_hosts = set()
    try:
        for index, record in enumerate(records, start=1):
            result = download_one(
                record,
                output_dir,
                session,
                max_attempts=max_attempts,
                throttled_hosts=throttled_hosts,
            )
            append_status(status_path, result)
            results.append(result)

            print(
                f"[{index}/{len(records)}] "
                f"{record['image_id']}: {result['status']}"
            )

            if index < len(records) and delay > 0:
                time.sleep(delay)
    finally:
        if owns_session:
            session.close()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Download the licensed Open Images pilot subset."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status-file", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--max-attempts", type=int, default=5)
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.delay < 0:
        parser.error("--delay cannot be negative")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")

    records = load_manifest(args.manifest)
    if args.limit is not None:
        records = records[:args.limit]

    print(f"Images selected: {len(records)}")
    print(f"Output directory: {args.output_dir}")
    print(f"Status file: {args.status_file}")
    print(f"Delay between images: {args.delay}s")
    print("Sequential download mode enabled.")

    results = run_downloads(
        records,
        args.output_dir,
        args.status_file,
        delay=args.delay,
        max_attempts=args.max_attempts,
    )

    downloaded = sum(r["status"] == "downloaded" for r in results)
    present = sum(r["status"] == "already_present" for r in results)
    failed = sum(r["status"] == "failed" for r in results)

    print("\n=== DOWNLOAD SUMMARY ===")
    print("Downloaded:", downloaded)
    print("Already present and verified:", present)
    print("Failed:", failed)


if __name__ == "__main__":
    main()
