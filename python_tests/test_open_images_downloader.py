import base64
import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image

from download_open_images import (
    append_status,
    download_one,
    load_manifest,
    run_downloads,
)


def make_image_bytes():
    buffer = BytesIO()
    image = Image.new("RGB", (32, 24), (120, 80, 40))
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def make_mpo_bytes():
    first = Image.new("RGB", (32, 24), "red")
    second = Image.new("RGB", (32, 24), "blue")
    buffer = BytesIO()
    first.save(
        buffer,
        format="MPO",
        save_all=True,
        append_images=[second],
    )
    return buffer.getvalue()


def make_record(content=None):
    content = content if content is not None else make_image_bytes()
    return {
        "image_id": "test-image-001",
        "original_url": "https://example.org/image.jpg",
        "original_landing_url": "https://example.org/page",
        "license": "https://creativecommons.org/licenses/by/2.0/",
        "original_size_bytes": len(content),
        "original_md5": base64.b64encode(
            hashlib.md5(content).digest()
        ).decode(),
    }


class FakeResponse:
    def __init__(self, content=b"", status_code=200, headers=None):
        self.content = content
        self.status_code = status_code
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start:start + chunk_size]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"HTTP {self.status_code}", response=self
            )


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, *args, **kwargs):
        self.calls += 1
        if not self.responses:
            raise AssertionError("Unexpected additional HTTP request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class TestOpenImagesDownloader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.output = self.root / "images"
        self.content = make_image_bytes()
        self.record = make_record(self.content)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_download_valid_image_and_verify_checksum(self):
        session = FakeSession([FakeResponse(self.content)])

        result = download_one(
            self.record, self.output, session, max_attempts=1
        )

        self.assertEqual(result["status"], "downloaded")
        self.assertEqual(result["attempts"], 1)
        self.assertTrue(Path(result["path"]).exists())
        self.assertEqual(result["bytes"], len(self.content))
        self.assertEqual(result["format"], "JPEG")
        self.assertEqual((result["width"], result["height"]), (32, 24))
        self.assertTrue(
            download_one(
                self.record, self.output, session, max_attempts=1
            )["status"] == "already_present"
        )
        self.assertEqual(session.calls, 1)

    def test_mpo_image_is_downloaded_and_preserved(self):
        content = make_mpo_bytes()
        record = make_record(content)
        record["image_id"] = "test-mpo-001"
        record["original_url"] = "https://example.org/image.mpo"

        session = FakeSession([FakeResponse(content)])
        result = download_one(
            record, self.output, session, max_attempts=1
        )

        self.assertEqual(result["status"], "downloaded")
        self.assertEqual(result["format"], "MPO")
        self.assertEqual(result["width"], 32)
        self.assertEqual(result["height"], 24)
        self.assertTrue(result["path"].endswith(".mpo"))

        saved = Path(result["path"])
        self.assertEqual(saved.read_bytes(), content)

        with Image.open(saved) as image:
            self.assertEqual(image.format, "MPO")
            self.assertEqual(image.n_frames, 2)
            image.verify()

    def test_checksum_mismatch_is_rejected(self):
        wrong_content = self.content + b"extra"
        session = FakeSession([FakeResponse(wrong_content)])

        result = download_one(
            self.record, self.output, session, max_attempts=1
        )

        self.assertEqual(result["status"], "failed")
        self.assertIn("exceeds expected size", result["error"])
        self.assertEqual(list(self.output.iterdir()), [])

    def test_corrupt_image_is_rejected(self):
        corrupt = b"not-an-image" * 10
        record = make_record(corrupt)
        session = FakeSession([FakeResponse(corrupt)])

        result = download_one(
            record, self.output, session, max_attempts=1
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(list(self.output.iterdir()), [])

    def test_http_429_is_deferred_without_retry(self):
        session = FakeSession([FakeResponse(status_code=429)])

        result = download_one(
            self.record, self.output, session, max_attempts=5
        )

        self.assertEqual(result["status"], "deferred")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["host"], "example.org")
        self.assertEqual(session.calls, 1)

    def test_batch_skips_throttled_host_but_continues_other_hosts(self):
        first = dict(self.record, image_id="first")
        second = dict(self.record, image_id="second")
        third = dict(self.record, image_id="third")
        first["original_url"] = "https://same.example/first.jpg"
        second["original_url"] = "https://same.example/second.jpg"
        third["original_url"] = "https://other.example/third.jpg"

        session = FakeSession([
            FakeResponse(status_code=429),
            FakeResponse(self.content),
        ])

        with patch("download_open_images.time.sleep"):
            results = run_downloads(
                [first, second, third],
                self.output,
                self.root / "status.jsonl",
                delay=0,
                max_attempts=3,
                session=session,
            )

        self.assertEqual(
            [result["status"] for result in results],
            ["deferred", "deferred", "downloaded"],
        )
        self.assertEqual(results[1]["attempts"], 0)
        self.assertEqual(session.calls, 2)
        self.assertTrue(Path(results[2]["path"]).exists())

    def test_non_retryable_http_error_stops_immediately(self):
        session = FakeSession([FakeResponse(status_code=404)])

        result = download_one(
            self.record, self.output, session, max_attempts=5
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(session.calls, 1)

    def test_corrupt_existing_file_is_removed_and_redownloaded(self):
        self.output.mkdir(parents=True)
        bad_path = self.output / "test-image-001.jpg"
        bad_path.write_bytes(b"corrupt")

        session = FakeSession([FakeResponse(self.content)])
        result = download_one(
            self.record, self.output, session, max_attempts=1
        )

        self.assertEqual(result["status"], "downloaded")
        self.assertTrue(Path(result["path"]).exists())

    def test_manifest_rejects_duplicate_ids(self):
        path = self.root / "manifest.jsonl"
        path.write_text(
            json.dumps(self.record) + "\n" +
            json.dumps(self.record) + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "Duplicate image ID"):
            load_manifest(path)

    def test_manifest_rejects_unapproved_license(self):
        path = self.root / "manifest.jsonl"
        record = dict(self.record)
        record["license"] = "https://example.org/license"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unapproved licence"):
            load_manifest(path)

    def test_manifest_rejects_invalid_original_url(self):
        path = self.root / "manifest.jsonl"
        record = dict(self.record)
        record["original_url"] = "http://example.org/image.jpg"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Invalid original URL"):
            load_manifest(path)

    def test_status_is_appended_as_jsonl(self):
        path = self.root / "status.jsonl"
        append_status(path, {
            "image_id": "one",
            "status": "downloaded",
        })
        append_status(path, {
            "image_id": "two",
            "status": "failed",
        })

        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["image_id"], "one")
        self.assertEqual(rows[1]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
