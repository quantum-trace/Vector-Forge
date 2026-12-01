import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from dataset_catalog import DatasetCatalog
from dataset_catalog.visual_genome import (
    build_annotations,
    ingest_visual_genome,
)


class TestVisualGenomeAdapter(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "visual_genome"
        (self.root / "pilot/download_state").mkdir(parents=True)
        (self.root / "pilot/annotations").mkdir(parents=True)
        (self.root / "images").mkdir()

        self.db_path = Path(self.temp_dir.name) / "catalog.sqlite3"
        self.catalog = DatasetCatalog(self.db_path)
        self.catalog.initialize()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_jsonl(self, relative_path, records):
        path = self.root / relative_path
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")

    def create_fixture(self):
        image_bytes = b"visual-genome-test-image"
        image_path = self.root / "images/10.jpg"
        image_path.write_bytes(image_bytes)
        digest = hashlib.sha256(image_bytes).hexdigest()

        manifest = [{
            "image_id": 10,
            "width": 100,
            "height": 80,
            "url": "https://example.invalid/10.jpg",
            "bucket": "10-14",
            "selection_seed": 42,
            "selection_method": "test",
        }]

        downloads = [{
            "image_id": 10,
            "local_path": "images/10.jpg",
            "sha256": digest,
            "width": 100,
            "height": 80,
            "content_type": "image/jpeg",
        }]

        graph = [{
            "image_id": 10,
            "objects": [
                {
                    "object_id": 1,
                    "names": ["person", "man"],
                    "attributes": ["standing"],
                    "synsets": ["person.n.01"],
                    "x": 1, "y": 2, "w": 20, "h": 30,
                },
                {
                    "object_id": 2,
                    "names": ["bicycle"],
                    "attributes": [],
                    "synsets": ["bicycle.n.01"],
                    "x": 30, "y": 20, "w": 40, "h": 40,
                },
            ],
            "relationships": [
                {
                    "relationship_id": 100,
                    "subject_id": 1,
                    "object_id": 2,
                    "predicate": "riding",
                    "synsets": [],
                },
                {
                    "relationship_id": 101,
                    "subject_id": 1,
                    "object_id": 2,
                    "predicate": "",
                    "synsets": [],
                },
            ],
        }]

        self.write_jsonl("pilot/pilot_1000.jsonl", manifest)
        self.write_jsonl("pilot/download_state/downloaded.jsonl", downloads)
        self.write_jsonl("pilot/annotations/scene_graphs_1000.jsonl", graph)

    def test_empty_predicate_is_preserved(self):
        graph = {
            "image_id": 10,
            "objects": [
                {"object_id": 1, "names": ["person"]},
                {"object_id": 2, "names": ["bicycle"]},
            ],
            "relationships": [{
                "relationship_id": 101,
                "subject_id": 1,
                "object_id": 2,
                "predicate": "",
                "synsets": [],
            }],
        }

        rows = build_annotations(graph)
        relationship = rows[-1]

        self.assertEqual(relationship[0], "relationship")
        self.assertIsNone(relationship[4])

        metadata = json.loads(relationship[8])
        self.assertEqual(metadata["original_predicate"], "")
        self.assertEqual(metadata["predicate_status"], "missing")

    def test_missing_relationship_reference_is_rejected(self):
        graph = {
            "image_id": 10,
            "objects": [{"object_id": 1, "names": ["person"]}],
            "relationships": [{
                "relationship_id": 102,
                "subject_id": 1,
                "object_id": 999,
                "predicate": "near",
            }],
        }

        with self.assertRaisesRegex(ValueError, "Unresolved relationship"):
            build_annotations(graph)

    def test_dry_run_does_not_modify_catalogue(self):
        self.create_fixture()

        result = ingest_visual_genome(
            self.catalog, self.root, dry_run=True, expected_count=1
        )

        self.assertEqual(result["images"], 1)
        self.assertEqual(result["objects"], 2)
        self.assertEqual(result["relationships"], 2)
        self.assertEqual(result["annotations"], 4)
        self.assertEqual(self.catalog.get_counts()["images"], 0)

    def test_import_is_idempotent(self):
        self.create_fixture()

        first = ingest_visual_genome(self.catalog, self.root, expected_count=1)
        second = ingest_visual_genome(self.catalog, self.root, expected_count=1)

        self.assertEqual(first["images"], 1)
        self.assertEqual(second["images"], 1)

        counts = self.catalog.get_counts()
        self.assertEqual(counts["datasets"], 1)
        self.assertEqual(counts["images"], 1)
        self.assertEqual(counts["annotations"], 4)

        with self.catalog.connect() as connection:
            rows = connection.execute("""
                SELECT predicate, metadata_json
                FROM annotations
                WHERE annotation_type = 'relationship'
                ORDER BY id
            """).fetchall()

        self.assertEqual(len(rows), 2)
        missing = [row for row in rows if row["predicate"] is None]
        self.assertEqual(len(missing), 1)

        metadata = json.loads(missing[0]["metadata_json"])
        self.assertEqual(metadata["predicate_status"], "missing")


if __name__ == "__main__":
    unittest.main()
