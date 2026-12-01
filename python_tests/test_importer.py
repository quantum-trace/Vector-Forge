import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from external_sources import importer


def make_png(color="red"):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


def eligible_item():
    return {
        "provider": "openverse",
        "provider_asset_id": "asset-123",
        "title": "Red square",
        "image_url": "https://images.example.com/red.png",
        "source_url": "https://example.com/image/123",
        "license": "by 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "artist": "Example Artist",
        "attribution": "Photo by Example Artist",
    }


class FakeDB:
    def __init__(self, count=0):
        self.count = count
        self.records = {}
        self.deleted = []
        self.checkpoints = 0

    def __len__(self):
        return self.count

    def upsert(self, image_id, vector, metadata):
        self.records[image_id] = metadata
        self.count += 1

    def delete(self, image_id):
        if image_id in self.records:
            del self.records[image_id]
            self.count -= 1
            self.deleted.append(image_id)
            return True
        return False

    def checkpoint(self):
        self.checkpoints += 1


class TestExternalImporter(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image_dir = self.root / "images"
        self.image_dir.mkdir()
        self.mapping_file = self.root / "image_ids.json"
        self.mapping_file.write_text(
            json.dumps({"existing.png": 1}),
            encoding="utf-8",
        )

        self.existing_bytes = make_png()
        (self.image_dir / "existing.png").write_bytes(self.existing_bytes)

        self.db = FakeDB(count=1)
        self.embed_calls = []

    def tearDown(self):
        self.temp.cleanup()

    def embed(self, image):
        self.embed_calls.append(image.size)
        return [0.1] * 512

    def run_import(self, item=None, data=None):
        return importer.import_external_image(
            item or eligible_item(),
            data if data is not None else make_png("blue"),
            image_dir=self.image_dir,
            mapping_file=self.mapping_file,
            db=self.db,
            embed_image_fn=self.embed,
        )

    def test_successful_import_allocates_next_id(self):
        result = self.run_import()

        self.assertEqual(result["status"], "imported")
        self.assertEqual(result["image_id"], 2)
        self.assertEqual(result["count"], 2)
        self.assertEqual(len(self.db), 2)
        self.assertEqual(self.db.checkpoints, 1)
        self.assertEqual(self.embed_calls, [(32, 32)])

        mapping = json.loads(self.mapping_file.read_text())
        self.assertEqual(mapping[result["key"]], 2)

        image_path = self.image_dir / result["key"]
        sidecar_path = self.image_dir / f"{result['key']}.json"
        self.assertTrue(image_path.is_file())
        self.assertTrue(sidecar_path.is_file())

        metadata = json.loads(sidecar_path.read_text())
        self.assertEqual(metadata["license"], "by 4.0")
        self.assertEqual(metadata["provider"], "openverse")
        self.assertEqual(metadata["sha256"], result["sha256"])

    def test_duplicate_content_is_not_imported(self):
        result = self.run_import(data=self.existing_bytes)

        self.assertEqual(result["status"], "duplicate")
        self.assertEqual(result["image_id"], 1)
        self.assertEqual(len(self.db), 1)
        self.assertEqual(self.embed_calls, [])
        self.assertEqual(len(json.loads(self.mapping_file.read_text())), 1)

    def test_valid_cc0_license_is_accepted_without_attribution(self):
        item = eligible_item()
        item["license"] = "CC0 1.0"
        item["license_url"] = (
            "https://creativecommons.org/publicdomain/zero/1.0/"
        )
        item["artist"] = ""
        item["attribution"] = ""

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "imported")

    def test_fake_creative_commons_url_is_rejected(self):
        item = eligible_item()
        item["license_url"] = "https://example.com/licenses/by/4.0/"

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "ineligible")

    def test_mismatched_license_version_is_rejected(self):
        item = eligible_item()
        item["license"] = "by 3.0"

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "ineligible")

    def test_valid_cc_by_sa_license_is_accepted(self):
        item = eligible_item()
        item["license"] = "CC BY-SA 4.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-sa/4.0/"
        )

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "imported")
        self.assertEqual(result["image_id"], 2)

    def test_cc_by_sa_without_trailing_slash_is_accepted(self):
        item = eligible_item()
        item["license"] = "CC BY-SA 4.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-sa/4.0"
        )

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "imported")

    def test_cc_by_sa_with_wrong_url_is_rejected(self):
        item = eligible_item()
        item["license"] = "CC BY-SA 4.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by/4.0/"
        )

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "ineligible")

    def test_unknown_license_is_rejected(self):
        item = eligible_item()
        item["license"] = "Unknown"

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "ineligible")
        self.assertEqual(len(self.db), 1)
        self.assertEqual(self.embed_calls, [])

    def test_cc_by_without_attribution_is_rejected(self):
        item = eligible_item()
        item["artist"] = ""
        item["attribution"] = ""

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "ineligible")
        self.assertEqual(len(self.db), 1)

    def test_non_https_image_url_is_rejected(self):
        item = eligible_item()
        item["image_url"] = "http://images.example.com/red.png"

        result = self.run_import(item=item)

        self.assertEqual(result["status"], "ineligible")
        self.assertEqual(len(self.db), 1)

    def test_invalid_image_bytes_are_rejected(self):
        result = self.run_import(data=b"not an image")

        self.assertEqual(result["status"], "invalid_image")
        self.assertEqual(len(self.db), 1)
        self.assertEqual(self.embed_calls, [])

    def test_database_mapping_count_mismatch_is_rejected(self):
        self.db.count = 2

        with self.assertRaisesRegex(RuntimeError, "count mismatch"):
            self.run_import()

        self.assertEqual(self.embed_calls, [])
        self.assertEqual(len(json.loads(self.mapping_file.read_text())), 1)

    def test_mapping_write_failure_rolls_back_vector_and_files(self):
        original_atomic_write = importer._atomic_write
        calls = {"count": 0}

        def fail_mapping_write(path, data):
            calls["count"] += 1
            if calls["count"] == 3:
                raise OSError("simulated mapping write failure")
            return original_atomic_write(path, data)

        with patch.object(importer, "_atomic_write", side_effect=fail_mapping_write):
            with self.assertRaisesRegex(OSError, "simulated mapping"):
                self.run_import()

        self.assertEqual(len(self.db), 1)
        self.assertEqual(self.db.deleted, [2])
        self.assertEqual(self.db.checkpoints, 2)
        self.assertEqual(len(json.loads(self.mapping_file.read_text())), 1)

        imported_files = list(self.image_dir.glob("external_*"))
        self.assertEqual(imported_files, [])
    def test_cc_by_nc_nd_is_accepted_and_conditions_are_preserved(self):
        item = eligible_item()
        item["license"] = "CC BY-NC-ND 2.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-nc-nd/2.0/"
        )

        result = self.run_import(item=item)
        self.assertEqual(result["status"], "imported")

        metadata = json.loads(
            (self.image_dir / f"{result['key']}.json").read_text()
        )
        self.assertEqual(metadata["license_family"], "CC BY-NC-ND")
        self.assertEqual(metadata["license_version"], "2.0")
        self.assertFalse(metadata["commercial_use_allowed"])
        self.assertFalse(metadata["derivatives_allowed"])
        self.assertFalse(metadata["share_alike_required"])
        self.assertTrue(metadata["attribution_required"])

        db_metadata = self.db.records[result["image_id"]]
        self.assertFalse(db_metadata["commercial_use_allowed"])
        self.assertFalse(db_metadata["derivatives_allowed"])

    def test_cc_by_nc_is_accepted_as_noncommercial(self):
        item = eligible_item()
        item["license"] = "CC BY-NC 4.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-nc/4.0/"
        )

        result = self.run_import(item=item)
        self.assertEqual(result["status"], "imported")
        metadata = self.db.records[result["image_id"]]
        self.assertFalse(metadata["commercial_use_allowed"])
        self.assertTrue(metadata["derivatives_allowed"])

    def test_cc_by_nd_is_accepted_without_derivatives(self):
        item = eligible_item()
        item["license"] = "CC BY-ND 4.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-nd/4.0/"
        )

        result = self.run_import(item=item)
        self.assertEqual(result["status"], "imported")
        metadata = self.db.records[result["image_id"]]
        self.assertTrue(metadata["commercial_use_allowed"])
        self.assertFalse(metadata["derivatives_allowed"])

    def test_cc_by_nc_sa_is_accepted_with_all_conditions(self):
        item = eligible_item()
        item["license"] = "CC BY-NC-SA 4.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-nc-sa/4.0/"
        )

        result = self.run_import(item=item)
        self.assertEqual(result["status"], "imported")
        metadata = self.db.records[result["image_id"]]
        self.assertFalse(metadata["commercial_use_allowed"])
        self.assertTrue(metadata["derivatives_allowed"])
        self.assertTrue(metadata["share_alike_required"])

    def test_cc_by_nc_nd_wrong_url_is_rejected(self):
        item = eligible_item()
        item["license"] = "CC BY-NC-ND 2.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-nc/2.0/"
        )

        result = self.run_import(item=item)
        self.assertEqual(result["status"], "ineligible")
        self.assertEqual(len(self.db), 1)

    def test_all_rights_reserved_is_rejected(self):
        item = eligible_item()
        item["license"] = "All Rights Reserved"
        item["license_url"] = "https://example.com/all-rights-reserved"

        result = self.run_import(item=item)
        self.assertEqual(result["status"], "ineligible")
        self.assertEqual(len(self.db), 1)

    def test_nc_license_without_attribution_is_rejected(self):
        item = eligible_item()
        item["license"] = "CC BY-NC 4.0"
        item["license_url"] = (
            "https://creativecommons.org/licenses/by-nc/4.0/"
        )
        item["artist"] = ""
        item["attribution"] = ""

        result = self.run_import(item=item)
        self.assertEqual(result["status"], "ineligible")


    def test_wikimedia_public_domain_import(self):
        item = {
            "provider": "wikimedia",
            "provider_asset_id": "pd-123",
            "title": "Public domain image",
            "image_url": "https://upload.wikimedia.org/example.png",
            "source_url": (
                "https://commons.wikimedia.org/wiki/File:Example.jpg"
            ),
            "license": "Public domain",
            "license_url": "",
            "artist": "Example Photographer",
            "attribution": "",
            "provider_metadata": {
                "License": "pd",
                "UsageTerms": "Public domain",
            },
        }

        eligible, reason = importer._eligible_license(item)
        self.assertTrue(eligible, reason)

        result = self.run_import(item=item, data=make_png("green"))
        self.assertEqual(result["status"], "imported")

        metadata = self.db.records[result["image_id"]]
        self.assertEqual(metadata["license_family"], "Public Domain")
        self.assertFalse(metadata["attribution_required"])
        self.assertEqual(metadata["artist"], "Example Photographer")

    def test_public_domain_label_without_wikimedia_metadata_is_rejected(self):
        item = eligible_item()
        item["license"] = "Public domain"
        item["license_url"] = ""
        item["provider_metadata"] = {
            "License": "pd",
            "UsageTerms": "Public domain",
        }

        eligible, _ = importer._eligible_license(item)
        self.assertFalse(eligible)

    def test_wikimedia_public_domain_wrong_source_is_rejected(self):
        item = {
            "provider": "wikimedia",
            "image_url": "https://images.example.com/example.png",
            "source_url": "https://example.com/wiki/File:Example.jpg",
            "license": "Public domain",
            "license_url": "",
            "provider_metadata": {
                "License": "pd",
                "UsageTerms": "Public domain",
            },
        }

        eligible, _ = importer._eligible_license(item)
        self.assertFalse(eligible)

    def test_wikimedia_public_domain_missing_usage_terms_is_rejected(self):
        item = {
            "provider": "wikimedia",
            "image_url": "https://images.example.com/example.png",
            "source_url": (
                "https://commons.wikimedia.org/wiki/File:Example.jpg"
            ),
            "license": "Public domain",
            "license_url": "",
            "provider_metadata": {"License": "pd"},
        }

        eligible, _ = importer._eligible_license(item)
        self.assertFalse(eligible)


if __name__ == "__main__":
    unittest.main()
