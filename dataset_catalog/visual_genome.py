"""Idempotent Visual Genome pilot ingestion into the dataset catalogue."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

DATASET_KEY = "visual_genome_pilot_1000"
DATASET_NAME = "Visual Genome 1,000-image scene-graph pilot"
DATASET_URL = "https://visualgenome.org/"
LICENSE_POLICY = (
    "Image-level licensing is unverified. Preserve source provenance; "
    "do not infer redistribution permissions from dataset-level claims."
)


def read_jsonl(path):
    records = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            image_id = str(record["image_id"])
            if image_id in records:
                raise ValueError(f"Duplicate image ID {image_id} in {path}")
            records[image_id] = record
    return records


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_annotations(graph):
    objects = graph.get("objects")
    relationships = graph.get("relationships")

    if not isinstance(objects, list) or not isinstance(relationships, list):
        raise ValueError(f"Invalid graph structure for image {graph.get('image_id')}")

    object_map = {}
    rows = []

    for obj in objects:
        object_id = obj.get("object_id")
        if object_id is None or object_id in object_map:
            raise ValueError(f"Missing or duplicate object ID in image {graph['image_id']}")

        names = obj.get("names") or []
        if not names or not isinstance(names[0], str) or not names[0].strip():
            raise ValueError(f"Object {object_id} has no usable name")

        object_map[object_id] = obj

        x, y, width, height = (obj.get(k) for k in ("x", "y", "w", "h"))
        bbox = (x, y, width, height)

        if any(value is not None for value in bbox):
            if any(value is None for value in bbox):
                raise ValueError(f"Incomplete bbox for object {object_id}")
            if width < 0 or height < 0:
                raise ValueError(f"Negative bbox size for object {object_id}")

        rows.append((
            "object",
            names[0].strip(),
            None, None,
            x, y, width, height,
            json.dumps({
                "object_id": object_id,
                "names": names,
                "attributes": obj.get("attributes") or [],
                "synsets": obj.get("synsets") or [],
            }, ensure_ascii=False, sort_keys=True),
        ))

    for rel in relationships:
        subject_id = rel.get("subject_id")
        object_id = rel.get("object_id")

        if subject_id not in object_map or object_id not in object_map:
            raise ValueError(
                f"Unresolved relationship reference in image {graph['image_id']}"
            )

        predicate = rel.get("predicate")
        if not isinstance(predicate, str):
            raise ValueError(f"Non-string predicate in image {graph['image_id']}")

        normalized_predicate = predicate.strip() or None

        subject_names = object_map[subject_id].get("names") or []
        object_names = object_map[object_id].get("names") or []

        if not subject_names or not object_names:
            raise ValueError(f"Relationship references unnamed object in image {graph['image_id']}")

        rows.append((
            "relationship",
            None,
            subject_names[0].strip(),
            normalized_predicate,
            None, None, None, None,
            json.dumps({
                "relationship_id": rel.get("relationship_id"),
                "original_predicate": predicate,
                "predicate_status": "present" if normalized_predicate else "missing",
                "subject_id": subject_id,
                "object_id": object_id,
                "subject_names": subject_names,
                "object_names": object_names,
                "synsets": rel.get("synsets") or [],
            }, ensure_ascii=False, sort_keys=True),
        ))

    return rows


def prepare_records(root, expected_count=1000):
    root = Path(root)
    manifest = read_jsonl(root / "pilot/pilot_1000.jsonl")
    downloads = read_jsonl(root / "pilot/download_state/downloaded.jsonl")
    graphs = read_jsonl(root / "pilot/annotations/scene_graphs_1000.jsonl")

    if not (len(manifest) == len(downloads) == len(graphs) == expected_count):
        raise ValueError(
            f"Expected {expected_count} records in each file; got "
            f"{len(manifest)}, {len(downloads)}, {len(graphs)}"
        )

    if set(manifest) != set(downloads) or set(manifest) != set(graphs):
        raise ValueError("Image IDs do not match across manifest, downloads and graphs")

    prepared = []
    for image_id, item in manifest.items():
        download = downloads[image_id]
        graph = graphs[image_id]

        if str(graph.get("image_id")) != image_id:
            raise ValueError(f"Graph ID mismatch for image {image_id}")

        relative_path = Path(download["local_path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe local path for image {image_id}")

        image_path = root / relative_path
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        actual_hash = sha256_file(image_path)
        if actual_hash != download["sha256"]:
            raise ValueError(f"SHA-256 mismatch for image {image_id}")

        if item["width"] != download["width"] or item["height"] != download["height"]:
            raise ValueError(f"Image dimensions disagree for image {image_id}")

        annotations = build_annotations(graph)

        prepared.append({
            "image_id": image_id,
            "filename": str(relative_path),
            "width": item["width"],
            "height": item["height"],
            "source_url": item["url"],
            "sha256": actual_hash,
            "metadata_json": json.dumps({
                "dataset": "Visual Genome",
                "selection_bucket": item["bucket"],
                "selection_seed": item["selection_seed"],
                "selection_method": item["selection_method"],
                "object_count": len(graph["objects"]),
                "relationship_count": len(graph["relationships"]),
                "flickr_id": item.get("flickr_id"),
                "coco_id": item.get("coco_id"),
                "content_type": download.get("content_type"),
                "license_status": "unverified_per_image",
                "dataset_license_reference": download.get("dataset_license_reference"),
            }, ensure_ascii=False, sort_keys=True),
            "annotations": annotations,
        })

    return prepared


def ingest_visual_genome(
    catalog, root, batch_size=50, dry_run=False, expected_count=1000
):
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    prepared = prepare_records(root, expected_count=expected_count)

    total_objects = sum(
        sum(row[0] == "object" for row in item["annotations"])
        for item in prepared
    )
    total_relationships = sum(
        sum(row[0] == "relationship" for row in item["annotations"])
        for item in prepared
    )

    summary = {
        "images": len(prepared),
        "objects": total_objects,
        "relationships": total_relationships,
        "annotations": total_objects + total_relationships,
        "batches": (len(prepared) + batch_size - 1) // batch_size,
        "dry_run": dry_run,
    }

    if dry_run:
        return summary

    dataset_id = catalog.register_dataset(
        dataset_key=DATASET_KEY,
        name=DATASET_NAME,
        version="1,000-image-pilot",
        source_url=DATASET_URL,
        license_policy=LICENSE_POLICY,
        metadata={
            "selection_seed": 42,
            "selection_method": "density_stratified_weighted_ranking",
            "selection_is_representative": False,
            "image_count": len(prepared),
            "annotation_source": "Visual Genome scene graphs",
        },
    )

    for offset in range(0, len(prepared), batch_size):
        batch = prepared[offset:offset + batch_size]

        with catalog.transaction() as connection:
            for item in batch:
                connection.execute("""
                    INSERT INTO images (
                        dataset_id, source_image_id, filename,
                        image_available, width, height, source_url,
                        sha256, metadata_json
                    )
                    VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?)
                    ON CONFLICT(dataset_id, source_image_id)
                    DO UPDATE SET
                        filename = excluded.filename,
                        image_available = 1,
                        width = excluded.width,
                        height = excluded.height,
                        source_url = excluded.source_url,
                        sha256 = excluded.sha256,
                        metadata_json = excluded.metadata_json,
                        updated_at = CURRENT_TIMESTAMP
                """, (
                    dataset_id, item["image_id"], item["filename"],
                    item["width"], item["height"], item["source_url"],
                    item["sha256"], item["metadata_json"],
                ))

                image_row = connection.execute("""
                    SELECT id FROM images
                    WHERE dataset_id = ? AND source_image_id = ?
                """, (dataset_id, item["image_id"])).fetchone()

                image_db_id = image_row["id"]

                connection.execute(
                    "DELETE FROM annotations WHERE image_id = ?",
                    (image_db_id,),
                )

                connection.executemany("""
                    INSERT INTO annotations (
                        image_id, annotation_type, label, subject, predicate,
                        bbox_x, bbox_y, bbox_width, bbox_height, metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    (image_db_id, *row)
                    for row in item["annotations"]
                ])

    summary["dataset_id"] = dataset_id
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/visual_genome"))
    parser.add_argument("--database", type=Path, default=Path("datasets/catalog.sqlite3"))
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from dataset_catalog import DatasetCatalog

    catalog = DatasetCatalog(args.database)
    result = ingest_visual_genome(
        catalog, args.root, batch_size=args.batch_size, dry_run=args.dry_run
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
