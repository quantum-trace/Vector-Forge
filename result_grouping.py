import numpy as np

from PIL import Image

from duplicate_detection import (
    decide_duplicate,
    feature_cache_scope,
)
from fingerprint_cache import (
    resolve_image_path,
    connect_cache,
)
from duplicate_candidates import find_hybrid_candidates


def group_local_results(
    results, mapping, limit=20, db=None
):
    with feature_cache_scope():
        return _group_local_results(
            results, mapping, limit=limit, db=db
        )


def _group_local_results(
    results, mapping, limit=20, db=None
):
    id_to_key = {
        int(image_id): key
        for key, image_id in mapping.items()
    }

    groups = []
    loaded_images = {}

    candidate_cache = {}

    vector_cache = {}

    def get_stored_vector(image_id):
        if db is None:
            return None

        if image_id not in vector_cache:
            raw = db.get(image_id)

            if raw is None:
                vector_cache[image_id] = None
            else:
                vector = np.asarray(
                    raw, dtype=np.float32
                )

                norm = np.linalg.norm(vector)

                vector_cache[image_id] = (
                    vector / norm
                    if np.isfinite(norm) and norm > 0
                    else None
                )

        return vector_cache[image_id]

    def passes_fast_filter(id_a, id_b):
        hash_a = fingerprints.get(id_a)
        hash_b = fingerprints.get(id_b)

        vector_a = get_stored_vector(id_a)
        vector_b = get_stored_vector(id_b)

        # Preserve conservative fallback behaviour.
        if (
            hash_a is None
            or hash_b is None
            or vector_a is None
            or vector_b is None
        ):
            return True

        hash_distance = (
            int(hash_a, 16) ^ int(hash_b, 16)
        ).bit_count()

        if hash_distance <= 8:
            return True

        cosine_distance = float(np.clip(
            1.0 - np.dot(vector_a, vector_b),
            0.0,
            2.0,
        ))

        return cosine_distance <= 0.15

    fingerprints = {}

    if db is not None:
        conn = connect_cache()

        try:
            fingerprints = {
                int(image_id): phash
                for image_id, phash in conn.execute(
                    "SELECT image_id, phash FROM fingerprints"
                )
            }
        finally:
            conn.close()

    def get_candidates(image_id):
        if db is None:
            return None

        if image_id in candidate_cache:
            return candidate_cache[image_id]

        phash = fingerprints.get(image_id)
        vector = db.get(image_id)

        if phash is None or vector is None:
            return None

        candidates = find_hybrid_candidates(
            phash,
            vector,
            db,
            mapping,
            exclude_id=image_id,
            hash_threshold=8,
            hnsw_k=20,
        )

        candidate_cache[image_id] = {
            item["image_id"]
            for item in candidates
        }

        return candidate_cache[image_id]


    def load_image(image_id):
        if image_id not in loaded_images:
            key = id_to_key[image_id]
            path = resolve_image_path(key)

            with Image.open(path) as image:
                loaded_images[image_id] = image.copy()

        return loaded_images[image_id]

    ordered_results = sorted(
        results,
        key=lambda result: float(result[1]),
    )

    for result in ordered_results:
        image_id = int(result[0])
        distance = float(result[1])

        if image_id not in id_to_key:
            continue

        key = id_to_key[image_id]

        if not resolve_image_path(key).is_file():
            continue

        item = {
            "image_id": image_id,
            "image_key": key,
            "distance": distance,
        }

        matched = False

        for group in groups:
            representative = group["representative"]
            representative_id = representative["image_id"]

            if not passes_fast_filter(
                representative_id, image_id
            ):
                continue

            candidates = get_candidates(image_id)
            reverse_candidates = get_candidates(
                representative_id
            )

            if (
                candidates is not None
                and reverse_candidates is not None
                and representative_id not in candidates
                and image_id not in reverse_candidates
            ):
                continue

            try:
                decision = decide_duplicate(
                    load_image(representative_id),
                    load_image(image_id),
                )

            except Exception:
                # Preserve uncertain images independently.
                continue

            if decision["group_images"]:
                item["relationship"] = decision["classification"]
                group["variants"].append(item)
                matched = True
                break

        if not matched:
            if len(groups) < limit:
                groups.append({
                    "representative": item,
                    "variants": [],
                })

    return groups
