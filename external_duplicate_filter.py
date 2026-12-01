"""Visual duplicate detection across external and local images."""

import hashlib

from PIL import Image, ImageOps

from fingerprint_cache import (
    connect_cache,
    resolve_image_path,
)

from duplicate_candidates import find_hybrid_candidates

from duplicate_detection import (
    perceptual_hash,
    decide_duplicate,
    feature_cache_scope,
)


class ExternalDuplicateChecker:

    def __init__(self, db, mapping):

        self.db = db
        self.mapping = mapping

        self.id_to_key = {
            int(value): key
            for key, value in mapping.items()
        }

        self.checked = 0
        self.filtered = 0
        self.errors = 0
        self.related = []

        self.sha_index = {}
        self.pixel_index = {}

        conn = connect_cache()

        try:
            rows = conn.execute("""
                SELECT image_id, image_key,
                       sha256, pixel_hash
                FROM fingerprints
            """).fetchall()
        finally:
            conn.close()

        for image_id, key, sha, pixel in rows:

            if self.id_to_key.get(image_id) != key:
                continue

            if not resolve_image_path(key).is_file():
                continue

            self.sha_index.setdefault(
                sha, []
            ).append(key)

            self.pixel_index.setdefault(
                pixel, []
            ).append(key)

    def __call__(
        self, item, image_bytes, image, vector
    ):

        self.checked += 1

        sha = hashlib.sha256(
            image_bytes
        ).hexdigest()

        if sha in self.sha_index:

            self.filtered += 1

            print(
                "Exact file duplicate:",
                self.sha_index[sha][0],
                flush=True,
            )

            return True

        rgb = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        width, height = rgb.size

        pixel_hash = hashlib.sha256(
            f"{width}x{height}:RGB:".encode()
            + rgb.tobytes()
        ).hexdigest()

        if pixel_hash in self.pixel_index:

            self.filtered += 1

            print(
                "Exact pixel duplicate:",
                self.pixel_index[pixel_hash][0],
                flush=True,
            )

            return True

        phash = str(perceptual_hash(rgb))

        candidates = find_hybrid_candidates(
            phash,
            vector,
            self.db,
            self.mapping,
            hash_threshold=8,
            hnsw_k=20,
        )

        with feature_cache_scope():

            for candidate in candidates:

                distance = candidate.get(
                    "cosine_distance"
                )

                hash_distance = candidate.get(
                    "phash_distance"
                )

                if not (
                    (distance is not None
                     and distance <= 0.15)
                    or
                    (hash_distance is not None
                     and hash_distance <= 8)
                ):
                    continue

                key = candidate["image_key"]
                path = resolve_image_path(key)

                if not path.is_file():
                    continue

                try:
                    with Image.open(path) as local:

                        decision = decide_duplicate(
                            local, rgb
                        )

                except Exception as exc:

                    self.errors += 1

                    print(
                        "Duplicate comparison error:",
                        key, str(exc),
                        flush=True,
                    )

                    continue

                if decision["reject_import"]:

                    self.filtered += 1

                    print(
                        "Confirmed local duplicate:",
                        key,
                        flush=True,
                    )

                    return True

                if decision["group_images"]:

                    self.related.append({
                        "external_title": item.get(
                            "title", ""
                        ),
                        "local_key": key,
                        "classification":
                            decision["classification"],
                        "action": decision["action"],
                    })

                    print(
                        "Related external image:",
                        decision["classification"],
                        key,
                        flush=True,
                    )

        return False

    def report(self):

        return {
            "checked": self.checked,
            "filtered": self.filtered,
            "errors": self.errors,
            "related": self.related,
        }
