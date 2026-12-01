"""Streaming metadata ingestion for the MS COCO 2017 dataset."""

import json
from pathlib import Path

import pyarrow.parquet as pq


COCO_DATASET_KEY = "coco_2017"
COCO_DATASET_NAME = "MS COCO 2017"

REQUIRED_COLUMNS = {
    "image_id",
    "file_name",
    "coco_url",
    "height",
    "width",
    "license",
    "date_captured",
    "flickr_url",
    "ids",
    "captions",
}


def import_coco_parquet(
    catalog,
    parquet_path,
    mapping_path,
    images_dir,
    batch_size=1000,
):
    """
    Import COCO image metadata and captions into the dataset catalogue.

    Existing vector IDs are linked from image_ids.json.
    Images are not downloaded or indexed by this function.

    Each Parquet batch is committed independently. Re-running the
    import updates existing image records and replaces their captions,
    avoiding duplicate records and captions.
    """
    parquet_path = Path(parquet_path)
    mapping_path = Path(mapping_path)
    images_dir = Path(images_dir)

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    for path in (parquet_path, mapping_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    with mapping_path.open(encoding="utf-8") as file:
        vector_mapping = json.load(file)

    if not isinstance(vector_mapping, dict):
        raise ValueError("image_ids.json must contain a JSON object")

    for key, value in vector_mapping.items():
        if not isinstance(key, str) or not isinstance(value, int):
            raise ValueError("Invalid image_ids.json mapping entry")
        if isinstance(value, bool) or value < 1:
            raise ValueError(f"Invalid vector ID for mapping key {key!r}")

    parquet = pq.ParquetFile(parquet_path)
    available_columns = set(parquet.schema_arrow.names)
    missing_columns = REQUIRED_COLUMNS - available_columns

    if missing_columns:
        raise ValueError(
            f"COCO Parquet is missing columns: {sorted(missing_columns)}"
        )

    dataset_id = catalog.register_dataset(
        dataset_key=COCO_DATASET_KEY,
        name=COCO_DATASET_NAME,
        version="2017",
        source_url="https://cocodataset.org/",
        license_policy=(
            "Original COCO licence IDs are preserved. "
            "No licence permissions are inferred."
        ),
        metadata={
            "source_file": parquet_path.name,
            "record_format": "COCO captions metadata",
            "image_downloads_performed": False,
        },
    )

    inserted_images = 0
    indexed_images = 0
    available_images = 0
    inserted_captions = 0
    processed_batches = 0

    columns = sorted(REQUIRED_COLUMNS)

    for batch in parquet.iter_batches(
        batch_size=batch_size,
        columns=columns,
    ):
        records = batch.to_pylist()

        with catalog.transaction() as connection:
            for record in records:
                source_image_id = str(record["image_id"])
                filename = Path(record["file_name"]).name
                local_path = images_dir / filename

                vector_id = vector_mapping.get(f"coco/{filename}")
                image_available = local_path.is_file()

                captions = record["captions"] or []
                caption_ids = record["ids"] or []

                if len(captions) != len(caption_ids):
                    raise ValueError(
                        f"Caption/ID count mismatch for COCO image "
                        f"{source_image_id}"
                    )

                metadata = {
                    "flickr_url": record["flickr_url"],
                    "date_captured": record["date_captured"],
                    "caption_ids": caption_ids,
                    "split": record["file_name"].split("/", 1)[0],
                }

                cursor = connection.execute("""
                    INSERT INTO images (
                        dataset_id,
                        source_image_id,
                        vector_id,
                        filename,
                        image_available,
                        width,
                        height,
                        source_url,
                        license_id,
                        metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(dataset_id, source_image_id)
                    DO UPDATE SET
                        vector_id = excluded.vector_id,
                        filename = excluded.filename,
                        image_available = excluded.image_available,
                        width = excluded.width,
                        height = excluded.height,
                        source_url = excluded.source_url,
                        license_id = excluded.license_id,
                        metadata_json = excluded.metadata_json,
                        updated_at = CURRENT_TIMESTAMP
                """, (
                    dataset_id,
                    source_image_id,
                    vector_id,
                    filename,
                    int(image_available),
                    record["width"],
                    record["height"],
                    record["coco_url"],
                    str(record["license"]),
                    json.dumps(
                        metadata,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                ))

                image_row = connection.execute("""
                    SELECT id FROM images
                    WHERE dataset_id = ? AND source_image_id = ?
                """, (dataset_id, source_image_id)).fetchone()

                image_id = image_row["id"]

                # Replace this image's captions so reruns stay idempotent.
                connection.execute(
                    "DELETE FROM captions WHERE image_id = ?",
                    (image_id,),
                )

                connection.executemany("""
                    INSERT INTO captions (
                        image_id, caption, source, language
                    )
                    VALUES (?, ?, ?, 'en')
                """, [
                    (
                        image_id,
                        caption.strip(),
                        "COCO Captions",
                    )
                    for caption in captions
                    if isinstance(caption, str) and caption.strip()
                ])

                inserted_images += 1
                inserted_captions += sum(
                    1 for caption in captions
                    if isinstance(caption, str) and caption.strip()
                )

                if vector_id is not None:
                    indexed_images += 1

                if image_available:
                    available_images += 1

        processed_batches += 1

    return {
        "dataset_id": dataset_id,
        "images_processed": inserted_images,
        "captions_processed": inserted_captions,
        "indexed_images": indexed_images,
        "locally_available_images": available_images,
        "batches_committed": processed_batches,
    }
