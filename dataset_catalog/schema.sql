CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    dataset_key TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    version TEXT,
    source_url TEXT,
    license_policy TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL,
    source_image_id TEXT NOT NULL,
    vector_id INTEGER UNIQUE,
    filename TEXT,
    image_available INTEGER NOT NULL DEFAULT 0
        CHECK (image_available IN (0, 1)),
    width INTEGER CHECK (width IS NULL OR width > 0),
    height INTEGER CHECK (height IS NULL OR height > 0),
    source_url TEXT,
    license_id TEXT,
    license_name TEXT,
    license_url TEXT,
    attribution TEXT,
    sha256 TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id)
        ON DELETE CASCADE,
    UNIQUE (dataset_id, source_image_id)
);

CREATE INDEX IF NOT EXISTS idx_images_dataset
    ON images(dataset_id);

CREATE INDEX IF NOT EXISTS idx_images_source_id
    ON images(source_image_id);

CREATE INDEX IF NOT EXISTS idx_images_available
    ON images(image_available);

CREATE INDEX IF NOT EXISTS idx_images_sha256
    ON images(sha256);

CREATE TABLE IF NOT EXISTS captions (
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL,
    caption TEXT NOT NULL,
    source TEXT,
    language TEXT NOT NULL DEFAULT 'en',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (image_id) REFERENCES images(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_captions_image
    ON captions(image_id);

CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL,
    annotation_type TEXT NOT NULL
        CHECK (annotation_type IN (
            'object', 'relationship', 'region', 'other'
        )),
    label TEXT,
    subject TEXT,
    predicate TEXT,
    object TEXT,
    bbox_x REAL,
    bbox_y REAL,
    bbox_width REAL,
    bbox_height REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (image_id) REFERENCES images(id)
        ON DELETE CASCADE,
    CHECK (
        (bbox_x IS NULL AND bbox_y IS NULL
         AND bbox_width IS NULL AND bbox_height IS NULL)
        OR
        (bbox_x IS NOT NULL AND bbox_y IS NOT NULL
         AND bbox_width IS NOT NULL AND bbox_height IS NOT NULL
         AND bbox_width >= 0 AND bbox_height >= 0)
    )
);

CREATE INDEX IF NOT EXISTS idx_annotations_image
    ON annotations(image_id);

CREATE INDEX IF NOT EXISTS idx_annotations_type
    ON annotations(annotation_type);

CREATE INDEX IF NOT EXISTS idx_annotations_label
    ON annotations(label);

CREATE INDEX IF NOT EXISTS idx_annotations_predicate
    ON annotations(predicate);
