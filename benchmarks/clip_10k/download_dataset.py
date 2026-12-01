from pathlib import Path
from io import BytesIO
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import json
import random
import os
import time

import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets/coco/coco_sample.parquet"
OUT = ROOT / "benchmarks/clip_10k"
IMAGE_DIR = OUT / "images"
MANIFEST = OUT / "download_manifest.json"
ERRORS = OUT / "download_errors.json"

TARGET = 10_000
SEED = 20261103
WORKERS = 8
MAX_IMAGE_BYTES = 20 * 1024 * 1024
TIMEOUT = (10, 30)
SAVE_INTERVAL = 50

lock = Lock()
manifest = {}
errors = []


def save_json_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def make_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "VectorForge-Research-Benchmark/1.0"
    })

    retry = Retry(
        total=3,
        connect=3,
        read=2,
        backoff_factor=0.7,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def download_one(record):
    filename = Path(record["file_name"]).name
    url = record["flickr_url"].replace("http://", "https://", 1)
    destination = IMAGE_DIR / filename

    if destination.exists():
        try:
            with Image.open(destination) as image:
                image.verify()
            with lock:
                manifest[filename] = {
                    "source_url": url,
                    "original_file_name": record["file_name"],
                    "status": "valid_existing",
                }
            return filename, True, "already valid"
        except Exception:
            return filename, False, "existing file is invalid; left untouched"

    session = make_session()
    temporary = destination.with_name(destination.name + ".part")

    try:
        with session.get(url, timeout=TIMEOUT, stream=True) as response:
            response.raise_for_status()

            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_IMAGE_BYTES:
                raise ValueError("Image exceeds 20 MB limit")

            content = bytearray()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                content.extend(chunk)
                if len(content) > MAX_IMAGE_BYTES:
                    raise ValueError("Image exceeds 20 MB limit")

        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            image.verify()

        if image_format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError(f"Unsupported image format: {image_format}")

        with Image.open(BytesIO(content)) as image:
            image.load()
            width, height = image.size

        if width < 1 or height < 1:
            raise ValueError("Invalid image dimensions")

        with open(temporary, "xb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, destination)

        with lock:
            manifest[filename] = {
                "source_url": url,
                "original_file_name": record["file_name"],
                "format": image_format,
                "width": width,
                "height": height,
                "bytes": len(content),
                "status": "downloaded",
            }

        return filename, True, "downloaded"

    except Exception as exc:
        temporary.unlink(missing_ok=True)
        return filename, False, str(exc)

    finally:
        session.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(
        SOURCE,
        columns=["file_name", "flickr_url"]
    )

    records = [
        row for row in table.to_pylist()
        if row["file_name"] and row["flickr_url"]
    ]

    filenames = [Path(row["file_name"]).name for row in records]
    if len(filenames) != len(set(filenames)):
        raise RuntimeError("Duplicate filenames in source metadata")

    if len(records) < TARGET:
        raise RuntimeError(f"Only {len(records)} eligible records available")

    selected = random.Random(SEED).sample(records, TARGET)

    if MANIFEST.exists():
        raise FileExistsError(
            f"{MANIFEST} already exists. Inspect it before running again."
        )

    print(f"Source records: {len(records)}")
    print(f"Selected records: {TARGET}")
    print(f"Selection seed: {SEED}")
    print(f"Workers: {WORKERS}")
    print("Starting downloads...\n")

    completed = 0
    succeeded = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = [executor.submit(download_one, row) for row in selected]

        for future in as_completed(futures):
            filename, ok, message = future.result()
            completed += 1

            if ok:
                succeeded += 1
            else:
                failed += 1
                errors.append({
                    "filename": filename,
                    "error": message,
                })

            if completed % SAVE_INTERVAL == 0 or completed == TARGET:
                with lock:
                    save_json_atomic(MANIFEST, manifest)
                    save_json_atomic(ERRORS, errors)

                print(
                    f"Progress: {completed}/{TARGET} | "
                    f"Valid: {succeeded} | Failed: {failed}"
                )

    with lock:
        save_json_atomic(MANIFEST, manifest)
        save_json_atomic(ERRORS, errors)

    print("\nDownload phase finished.")
    print(f"Selected: {TARGET}")
    print(f"Valid images: {succeeded}")
    print(f"Failed: {failed}")
    print(f"Manifest: {MANIFEST}")
    print(f"Errors: {ERRORS}")
    print(f"Image directory: {IMAGE_DIR}")


if __name__ == "__main__":
    main()
