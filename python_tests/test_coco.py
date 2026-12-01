import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dataset_catalog import DatasetCatalog
from dataset_catalog.coco import import_coco_parquet


def make_record(image_id, filename=None, captions=None, caption_ids=None):
    captions = captions if captions is not None else ["A person walking."]
    caption_ids = caption_ids if caption_ids is not None else list(
        range(image_id * 10, image_id * 10 + len(captions))
    )

    return {
        "license": 3,
        "file_name": filename or f"train2017/{image_id:012d}.jpg",
        "coco_url": f"https://example.org/{image_id}.jpg",
        "height": 480,
        "width": 640,
        "date_captured": "2013-11-14 11:18:45",
        "flickr_url": f"https://example.org/flickr-{image_id}.jpg",
        "image_id": image_id,
        "ids": caption_ids,
        "captions": captions,
    }


class TestCOCOImport(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.images_dir = self.root / "images"
        self.images_dir.mkdir()

        self.parquet_path = self.root / "sample.parquet"
        self.mapping_path = self.root / "image_ids.json"

        self.catalog = DatasetCatalog(self.root / "catalog.sqlite3")
        self.catalog.initialize()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_parquet(self, records):
        pq.write_table(
            pa.Table.from_pylist(records),
            self.parquet_path,
        )

    def write_mapping(self, mapping):
        self.mapping_path.write_text(
            json.dumps(mapping),
            encoding="utf-8",
        )

    def run_import(self, batch_size=1000):
        return import_coco_parquet(
            self.catalog,
            self.parquet_path,
            self.mapping_path,
            self.images_dir,
            batch_size=batch_size,
        )

    def test_import_preserves_metadata_and_existing_vector_id(self):
        record = make_record(
            1,
            captions=["A cyclist.", "A person riding a bicycle."],
            caption_ids=[101, 102],
        )
        self.write_parquet([record])
        self.write_mapping({"coco/000000000001.jpg": 42})
        (self.images_dir / "000000000001.jpg").write_bytes(b"test")

        result = self.run_import()

        self.assertEqual(result["images_processed"], 1)
        self.assertEqual(result["captions_processed"], 2)
        self.assertEqual(result["indexed_images"], 1)
        self.assertEqual(result["locally_available_images"], 1)

        with self.catalog.connect() as connection:
            image = connection.execute(
                "SELECT * FROM images"
            ).fetchone()
            metadata = json.loads(image["metadata_json"])
            captions = connection.execute(
                "SELECT caption FROM captions ORDER BY caption"
            ).fetchall()

        self.assertEqual(image["vector_id"], 42)
        self.assertEqual(image["license_id"], "3")
        self.assertEqual(image["image_available"], 1)
        self.assertEqual(metadata["caption_ids"], [101, 102])
        self.assertEqual(metadata["date_captured"], record["date_captured"])
        self.assertEqual(len(captions), 2)

    def test_missing_local_image_has_null_vector_id(self):
        self.write_parquet([make_record(2)])
        self.write_mapping({})

        self.run_import()

        with self.catalog.connect() as connection:
            image = connection.execute(
                "SELECT vector_id, image_available FROM images"
            ).fetchone()

        self.assertIsNone(image["vector_id"])
        self.assertEqual(image["image_available"], 0)

    def test_rerun_does_not_duplicate_images_or_captions(self):
        self.write_parquet([
            make_record(1, captions=["First caption.", "Second caption."]),
        ])
        self.write_mapping({})

        self.run_import()
        self.run_import()

        self.assertEqual(
            self.catalog.get_counts(),
            {
                "datasets": 1,
                "images": 1,
                "captions": 2,
                "annotations": 0,
            },
        )

    def test_reimport_replaces_outdated_captions(self):
        self.write_mapping({})

        self.write_parquet([
            make_record(1, captions=["Old caption."]),
        ])
        self.run_import()

        self.write_parquet([
            make_record(1, captions=["Updated caption."]),
        ])
        self.run_import()

        with self.catalog.connect() as connection:
            captions = connection.execute(
                "SELECT caption FROM captions"
            ).fetchall()

        self.assertEqual([row["caption"] for row in captions], ["Updated caption."])

    def test_caption_id_mismatch_rolls_back_batch(self):
        self.write_parquet([
            make_record(1),
            make_record(2, captions=["One.", "Two."], caption_ids=[201]),
        ])
        self.write_mapping({})

        with self.assertRaises(ValueError):
            self.run_import(batch_size=2)

        self.assertEqual(self.catalog.get_counts()["images"], 0)
        self.assertEqual(self.catalog.get_counts()["captions"], 0)

    def test_invalid_batch_size_is_rejected(self):
        self.write_parquet([make_record(1)])
        self.write_mapping({})

        with self.assertRaises(ValueError):
            self.run_import(batch_size=0)

    def test_missing_input_file_is_rejected(self):
        self.write_mapping({})

        with self.assertRaises(FileNotFoundError):
            self.run_import()

    def test_invalid_vector_mapping_is_rejected(self):
        self.write_parquet([make_record(1)])
        self.write_mapping({"coco/000000000001.jpg": "not-an-integer"})

        with self.assertRaises(ValueError):
            self.run_import()


if __name__ == "__main__":
    unittest.main()
