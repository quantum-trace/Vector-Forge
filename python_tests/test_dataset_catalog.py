import sqlite3
import tempfile
import unittest
from pathlib import Path

from dataset_catalog import DatasetCatalog
from dataset_catalog.database import SCHEMA_VERSION


class TestDatasetCatalog(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "catalog.sqlite3"
        self.catalog = DatasetCatalog(self.db_path)
        self.catalog.initialize()

    def tearDown(self):
        self.temp_dir.cleanup()

    def register_dataset(self):
        return self.catalog.register_dataset(
            "coco",
            "MS COCO",
            version="2017",
            source_url="https://cocodataset.org/",
            license_policy="Per-image licence metadata",
            metadata={"split": "train"},
        )

    def test_initialization_and_schema_version(self):
        with self.catalog.connect() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            tables = {
                row["name"]
                for row in connection.execute("""
                    SELECT name FROM sqlite_master WHERE type = 'table'
                """)
            }

        self.assertEqual(version, SCHEMA_VERSION)
        self.assertTrue({"datasets", "images", "captions", "annotations"} <= tables)

    def test_repeated_initialization(self):
        self.catalog.initialize()
        self.assertEqual(self.catalog.get_counts()["datasets"], 0)

    def test_dataset_registration_and_reregistration(self):
        first_id = self.register_dataset()
        second_id = self.catalog.register_dataset(
            "coco",
            "MS COCO Updated",
            version="2017",
            metadata={"split": "validation"},
        )

        self.assertEqual(first_id, second_id)
        self.assertEqual(self.catalog.get_counts()["datasets"], 1)

        with self.catalog.connect() as connection:
            row = connection.execute(
                "SELECT name, metadata_json FROM datasets WHERE id = ?",
                (first_id,),
            ).fetchone()

        self.assertEqual(row["name"], "MS COCO Updated")
        self.assertIn("validation", row["metadata_json"])

    def test_dataset_requires_key_and_name(self):
        with self.assertRaises(ValueError):
            self.catalog.register_dataset("", "Dataset")

        with self.assertRaises(ValueError):
            self.catalog.register_dataset("dataset", "")

    def test_image_insertion_with_optional_vector_id(self):
        dataset_id = self.register_dataset()

        image_id = self.catalog.add_image(
            dataset_id,
            "12345",
            filename="000000012345.jpg",
            image_available=True,
            width=640,
            height=480,
            vector_id=42,
        )

        image = self.catalog.get_image(image_id)
        self.assertEqual(image["source_image_id"], "12345")
        self.assertEqual(image["vector_id"], 42)
        self.assertEqual(image["image_available"], 1)

        second_id = self.catalog.add_image(dataset_id, "12346")
        self.assertIsNone(self.catalog.get_image(second_id)["vector_id"])

    def test_duplicate_source_image_id_is_rejected(self):
        dataset_id = self.register_dataset()
        self.catalog.add_image(dataset_id, "12345")

        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_image(dataset_id, "12345")

    def test_vector_id_must_be_unique(self):
        dataset_id = self.register_dataset()
        self.catalog.add_image(dataset_id, "12345", vector_id=10)

        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_image(dataset_id, "12346", vector_id=10)

    def test_image_requires_existing_dataset(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_image(9999, "12345")

    def test_multiple_captions(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")

        inserted = self.catalog.add_captions(
            image_id,
            ["A person riding a bicycle.", "A cyclist on a road."],
            source="COCO captions",
        )

        self.assertEqual(inserted, 2)
        self.assertEqual(self.catalog.get_counts()["captions"], 2)

    def test_empty_caption_is_rejected(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")

        with self.assertRaises(ValueError):
            self.catalog.add_captions(image_id, ["Valid caption", "  "])

        self.assertEqual(self.catalog.get_counts()["captions"], 0)

    def test_caption_requires_existing_image(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_captions(9999, ["A caption"])

    def test_object_and_relationship_annotations(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")

        inserted = self.catalog.add_annotations(image_id, [
            {
                "annotation_type": "object",
                "label": "bicycle",
                "bbox_x": 10,
                "bbox_y": 20,
                "bbox_width": 100,
                "bbox_height": 80,
            },
            {
                "annotation_type": "relationship",
                "subject": "person",
                "predicate": "riding",
                "object": "bicycle",
            },
        ])

        self.assertEqual(inserted, 2)
        self.assertEqual(self.catalog.get_counts()["annotations"], 2)

    def test_invalid_annotation_type_is_rejected(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")

        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_annotations(
                image_id,
                [{"annotation_type": "invalid"}],
            )

    def test_incomplete_bounding_box_is_rejected(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")

        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_annotations(image_id, [{
                "annotation_type": "object",
                "label": "person",
                "bbox_x": 10,
                "bbox_y": 20,
            }])

    def test_negative_bounding_box_size_is_rejected(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")

        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_annotations(image_id, [{
                "annotation_type": "object",
                "bbox_x": 10,
                "bbox_y": 20,
                "bbox_width": -5,
                "bbox_height": 20,
            }])

    def test_unknown_annotation_fields_are_rejected(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")

        with self.assertRaises(ValueError):
            self.catalog.add_annotations(image_id, [{
                "annotation_type": "object",
                "unexpected_field": "value",
            }])

    def test_annotation_requires_existing_image(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add_annotations(
                9999,
                [{"annotation_type": "object", "label": "person"}],
            )

    def test_dataset_deletion_cascades(self):
        dataset_id = self.register_dataset()
        image_id = self.catalog.add_image(dataset_id, "12345")
        self.catalog.add_captions(image_id, ["A person."])
        self.catalog.add_annotations(
            image_id,
            [{"annotation_type": "object", "label": "person"}],
        )

        with self.catalog.transaction() as connection:
            connection.execute(
                "DELETE FROM datasets WHERE id = ?", (dataset_id,)
            )

        self.assertEqual(
            self.catalog.get_counts(),
            {"datasets": 0, "images": 0, "captions": 0, "annotations": 0},
        )

    def test_transaction_rolls_back_on_exception(self):
        dataset_id = self.register_dataset()

        with self.assertRaises(RuntimeError):
            with self.catalog.transaction() as connection:
                connection.execute(
                    "INSERT INTO images (dataset_id, source_image_id) VALUES (?, ?)",
                    (dataset_id, "rollback-test"),
                )
                raise RuntimeError("Simulated failure")

        self.assertEqual(self.catalog.get_counts()["images"], 0)

    def test_newer_schema_version_is_rejected(self):
        newer_path = Path(self.temp_dir.name) / "newer.sqlite3"
        connection = sqlite3.connect(newer_path)
        connection.execute("PRAGMA user_version = 999")
        connection.close()

        newer_catalog = DatasetCatalog(newer_path)

        with self.assertRaises(RuntimeError):
            newer_catalog.initialize()

    def test_unversioned_existing_database_is_not_modified(self):
        existing_path = Path(self.temp_dir.name) / "existing.sqlite3"
        connection = sqlite3.connect(existing_path)
        connection.execute("CREATE TABLE existing_data (id INTEGER)")
        connection.commit()
        connection.close()

        existing_catalog = DatasetCatalog(existing_path)

        with self.assertRaises(RuntimeError):
            existing_catalog.initialize()

        connection = sqlite3.connect(existing_path)
        table = connection.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'existing_data'
        """).fetchone()
        connection.close()

        self.assertIsNotNone(table)


if __name__ == "__main__":
    unittest.main()
