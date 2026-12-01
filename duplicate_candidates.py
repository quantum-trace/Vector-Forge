from fingerprint_cache import connect_cache


def hamming_distance(hash_a, hash_b):
    return (
        int(hash_a, 16) ^ int(hash_b, 16)
    ).bit_count()


def find_hash_candidates(
    phash,
    max_distance=8,
    exclude_id=None
):
    conn = connect_cache()

    try:
        rows = conn.execute("""
            SELECT image_id, image_key, phash
            FROM fingerprints
        """).fetchall()
    finally:
        conn.close()

    candidates = []

    for image_id, key, stored_hash in rows:

        if image_id == exclude_id:
            continue

        distance = hamming_distance(
            phash, stored_hash
        )

        if distance <= max_distance:
            candidates.append({
                "image_id": image_id,
                "image_key": key,
                "phash_distance": distance,
            })

    candidates.sort(
        key=lambda item: item["phash_distance"]
    )

    return candidates


def find_hybrid_candidates(
    phash,
    vector,
    db,
    mapping,
    exclude_id=None,
    hash_threshold=8,
    hnsw_k=20,
):
    """Combine perceptual hash and HNSW candidates."""

    id_to_key = {
        int(value): key
        for key, value in mapping.items()
    }

    merged = {}

    hash_candidates = find_hash_candidates(
        phash,
        max_distance=hash_threshold,
        exclude_id=exclude_id,
    )

    for item in hash_candidates:
        image_id = int(item["image_id"])

        if image_id not in id_to_key:
            continue

        merged[image_id] = {
            "image_id": image_id,
            "image_key": id_to_key[image_id],
            "phash_distance": item["phash_distance"],
            "cosine_distance": None,
            "sources": ["phash"],
        }

    search_k = min(
        len(mapping),
        hnsw_k + int(exclude_id is not None)
    )

    if search_k > 0:

        results = db.search(vector, k=search_k)

        count = 0

        for result in results:

            image_id = int(result[0])

            if image_id == exclude_id:
                continue

            if image_id not in id_to_key:
                continue

            if count >= hnsw_k:
                break

            count += 1

            if image_id not in merged:
                merged[image_id] = {
                    "image_id": image_id,
                    "image_key": id_to_key[image_id],
                    "phash_distance": None,
                    "cosine_distance": None,
                    "sources": [],
                }

            merged[image_id]["cosine_distance"] = float(
                result[1]
            )

            merged[image_id]["sources"].append("hnsw")

    return list(merged.values())
