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


def _incremental_grouping(
    mapping, limit=40, db=None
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

    result = yield groups

    while True:
        image_id = int(result[0])
        distance = float(result[1])

        if image_id not in id_to_key:
            result = yield groups
            continue

        key = id_to_key[image_id]

        if not resolve_image_path(key).is_file():
            result = yield groups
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

        result = yield groups


class IncrementalResultGrouper:
    """Maintain duplicate grouping state for one search."""

    def __init__(self, mapping, db=None, limit=40):

        self.mapping = mapping
        self.db = db
        self.limit = limit

        self._generator = None
        self._scope = None
        self._groups = []
        self._processed = []
        self._metadata = {}
        self._last_distance = float("-inf")

        self.comparison_inputs = 0
        self.callback_calls = 0

    def __enter__(self):

        if self._generator is not None:
            raise RuntimeError("Grouper already active")

        self._scope = feature_cache_scope()
        self._scope.__enter__()

        try:
            self._generator = _incremental_grouping(
                self.mapping,
                limit=self.limit,
                db=self.db,
            )

            self._groups = next(self._generator)

        except BaseException:
            self._generator = None
            self._scope.__exit__(None, None, None)
            self._scope = None
            raise

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        try:
            if self._generator is not None:
                self._generator.close()
        finally:
            self._generator = None

            if self._scope is not None:
                self._scope.__exit__(
                    exc_type, exc_value, traceback
                )

            self._scope = None

        return False

    def __call__(self, accepted):

        if self._generator is None:
            raise RuntimeError("Grouper is not active")

        self.callback_calls += 1

        ids = [
            int(item["image_id"])
            for item in accepted
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate candidate IDs")

        if ids[:len(self._processed)] != self._processed:
            raise ValueError(
                "Accepted candidates must be append-only"
            )

        for item in accepted[len(self._processed):]:

            image_id = int(item["image_id"])
            distance = float(item["distance"])

            if distance < self._last_distance:
                raise ValueError(
                    "Candidates must arrive in distance order"
                )

            self._metadata[image_id] = dict(item)

            self._groups = self._generator.send(
                (image_id, distance)
            )

            self._processed.append(image_id)
            self._last_distance = distance
            self.comparison_inputs += 1

        # Return independent snapshots with relevance metadata.
        output = []

        for group in self._groups:

            rep = dict(group["representative"])

            rep.update(
                self._metadata[rep["image_id"]]
            )

            variants = []

            for variant in group["variants"]:

                entry = dict(variant)

                entry.update(
                    self._metadata[entry["image_id"]]
                )

                variants.append(entry)

            output.append({
                "representative": rep,
                "variants": variants,
            })

        return output

    def stats(self):

        return {
            "callback_calls": self.callback_calls,
            "unique_candidates_processed": len(
                self._processed
            ),
            "grouping_inputs": self.comparison_inputs,
            "groups": len(self._groups),
        }
