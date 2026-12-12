"""Semantic verification and ranking for external image candidates."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from io import BytesIO
import warnings

import numpy as np
import torch
from PIL import Image, ImageFile


from external_sources.importer import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    SUPPORTED_FORMATS,
)


def validate_external_image(image_bytes):
    """Validate image bytes and return a safe RGB Pillow image."""

    if not image_bytes:
        raise ValueError("Empty image data.")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB size limit.")

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)

        try:
            with Image.open(BytesIO(image_bytes)) as image:
                if image.format not in SUPPORTED_FORMATS:
                    raise ValueError("Unsupported image format.")

                width, height = image.size

                if width <= 0 or height <= 0:
                    raise ValueError("Invalid image dimensions.")

                if width * height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds the pixel limit.")

                image.verify()

            with Image.open(BytesIO(image_bytes)) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds the pixel limit.")

                return image.convert("RGB")

        except (Image.DecompressionBombError,
                Image.DecompressionBombWarning) as exc:
            raise ValueError("Unsafe image dimensions.") from exc
        except (OSError, SyntaxError) as exc:
            raise ValueError("Invalid or corrupted image.") from exc


def rank_external_candidates(
    candidates,
    reference_vector,
    model,
    preprocess,
    fetch_image,
    limit=8,
    max_candidates=40,
    duplicate_checker=None,
    relevance_engine=None,
    query=None,
    relevance_threshold=0.35,
    verification_batch_size=2,
    semantic_vector=None,
    visual_floor=0.50,
):
    """
    Rank external candidates against a normalized CLIP reference vector.

    fetch_image(item) must return image bytes.
    Returns ranked candidate dictionaries with CLIP similarity scores.
    """

    if limit <= 0 or max_candidates <= 0:
        return []

    verify_relevance = relevance_engine is not None

    if verify_relevance:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Text relevance verification requires a query.")

        if not 0 <= relevance_threshold <= 1:
            raise ValueError("Invalid relevance threshold.")

        if verification_batch_size < 1:
            raise ValueError("Invalid verification batch size.")

    reference = np.asarray(reference_vector, dtype=np.float32).reshape(-1)

    if reference.size != 512:
        raise ValueError("Expected a 512-dimensional reference embedding.")

    reference_norm = np.linalg.norm(reference)

    if not np.isfinite(reference).all() or reference_norm == 0:
        raise ValueError("Invalid reference embedding.")

    reference = reference / reference_norm

    semantic_reference = None

    if semantic_vector is not None:
        semantic_reference = np.asarray(
            semantic_vector, dtype=np.float32
        ).reshape(-1)

        norm = np.linalg.norm(semantic_reference)

        if (
            semantic_reference.shape != reference.shape
            or not np.isfinite(semantic_reference).all()
            or not np.isfinite(norm)
            or norm <= 0
        ):
            raise ValueError("Invalid semantic embedding.")

        if not 0 <= visual_floor <= 1:
            raise ValueError("Invalid visual similarity floor.")

        semantic_reference = semantic_reference / norm

    ranked = []
    seen_urls = set()
    duplicate_count = 0
    duplicate_check_errors = 0

    unique_candidates = []

    for item in candidates[:max_candidates]:

        image_url = item.get("image_url") or item.get("thumbnail", "")

        if not image_url or image_url in seen_urls:
            continue

        seen_urls.add(image_url)
        unique_candidates.append(item)

    def safe_fetch(item):

        try:
            return fetch_image(item)

        except Exception:
            return None

    def download_batches():

        import os

        if os.environ.get("VF_FAST_DOWNLOAD", "0") == "1":

            started = perf_counter()

            successful = 0

            with ThreadPoolExecutor(max_workers=4) as executor:

                futures = [
                    executor.submit(safe_fetch, item)
                    for item in unique_candidates
                ]

                for item, future in zip(
                    unique_candidates, futures
                ):

                    image_bytes = future.result()

                    if image_bytes:
                        successful += 1
                        yield item, image_bytes

            print(
                "EXTERNAL CONTINUOUS DOWNLOAD:",
                {
                    "requested": len(unique_candidates),
                    "successful": successful,
                    "seconds": round(
                        perf_counter() - started, 3
                    ),
                    "workers": 4,
                },
                flush=True,
            )

            return


        with ThreadPoolExecutor(max_workers=4) as executor:

            for start in range(0, len(unique_candidates), 4):

                batch = unique_candidates[start:start + 4]

                started = perf_counter()

                downloaded = list(
                    executor.map(safe_fetch, batch)
                )

                print(
                    "EXTERNAL DOWNLOAD BATCH:",
                    {
                        "requested": len(batch),
                        "successful": sum(
                            data is not None
                            for data in downloaded
                        ),
                        "seconds": round(
                            perf_counter() - started, 3
                        ),
                    },
                    flush=True,
                )

                for item, image_bytes in zip(batch, downloaded):

                    if image_bytes:
                        yield item, image_bytes

    def encode_batch(batch):

        if not batch:
            return

        try:
            tensors = torch.stack([
                entry[3] for entry in batch
            ])

            with torch.inference_mode():
                embeddings = model.encode_image(tensors)
                embeddings = embeddings / embeddings.norm(
                    dim=-1, keepdim=True
                ).clamp_min(1e-12)

            vectors = embeddings.cpu().numpy()

            if len(vectors) != len(batch):
                raise ValueError("CLIP batch size mismatch.")

        except Exception as exc:

            print("CLIP BATCH FALLBACK:", str(exc), flush=True)

            # Preserve valid candidates if batch inference fails.
            for item, image_bytes, image, tensor in batch:
                try:
                    with torch.inference_mode():
                        embedding = model.encode_image(
                            tensor.unsqueeze(0)
                        )
                        embedding = embedding / embedding.norm(
                            dim=-1, keepdim=True
                        ).clamp_min(1e-12)

                    yield (
                        item,
                        image_bytes,
                        image,
                        embedding.squeeze(0).cpu().numpy(),
                    )
                except Exception:
                    continue

            return

        for entry, vector in zip(batch, vectors):
            item, image_bytes, image, _ = entry
            yield item, image_bytes, image, vector

    def encoded_candidates():

        batch = []

        for item, image_bytes in download_batches():

            try:
                image = validate_external_image(image_bytes)
                tensor = preprocess(image)
            except Exception:
                continue

            batch.append(
                (item, image_bytes, image, tensor)
            )

            if len(batch) >= 4:
                yield from encode_batch(batch)
                batch = []

        if batch:
            yield from encode_batch(batch)

    ranking_started = perf_counter()

    for item, image_bytes, image, vector in encoded_candidates():

        try:

            if vector.shape != reference.shape:
                continue

            similarity = float(np.dot(reference, vector))

            if not np.isfinite(similarity):
                continue

            semantic_similarity = similarity

            if semantic_reference is not None:
                if similarity < visual_floor:
                    continue

                semantic_similarity = float(
                    np.dot(semantic_reference, vector)
                )

                if not np.isfinite(semantic_similarity):
                    continue

            semantic_similarity = max(
                -1.0, min(1.0, semantic_similarity)
            )

            if duplicate_checker is not None:
                try:
                    is_duplicate = duplicate_checker(
                        item,
                        image_bytes,
                        image,
                        vector,
                    )

                    if is_duplicate:
                        duplicate_count += 1
                        continue

                except Exception:
                    # Preserve uncertain candidates.
                    duplicate_check_errors += 1

            result = dict(item)
            result["_validated_image_bytes"] = bytes(image_bytes)
            result["_clip_similarity"] = similarity
            result["_semantic_similarity"] = semantic_similarity

            if semantic_reference is not None:
                result["_visual_similarity"] = similarity
            result["_clip_distance"] = 1.0 - similarity
            if verify_relevance:
                result["_verification_image"] = image
                result["_verification_vector"] = vector.copy()

            ranked.append(result)

        except Exception:
            # A failed candidate should not interrupt the whole search.
            continue

    ranked.sort(
        key=lambda result: result["_clip_similarity"],
        reverse=True,
    )

    print(
        "EXTERNAL DOWNLOAD AND CLIP TIME:",
        round(perf_counter() - ranking_started, 3),
        "seconds",
        flush=True,
    )

    if duplicate_checker is not None:
        print(
            f"External duplicates filtered: {duplicate_count}",
            flush=True,
        )
        print(
            f"Duplicate check errors: {duplicate_check_errors}",
            flush=True,
        )

    if not verify_relevance:
        return ranked[:limit]

    from scene_query_profile import profile_query
    from hybrid_relevance import fuse_relevance

    profile = profile_query(query)

    import open_clip
    from visual_verification import VisualVerifier

    visual_verifier = VisualVerifier(
        profile,
        model,
        open_clip.get_tokenizer("ViT-B-32"),
    )

    visual_checked = 0
    visual_rejected = 0
    visual_errors = 0
    visual_detector_calls = 0

    accepted = []
    verified_count = 0
    rejected_count = 0
    cache_hits = 0
    inference_count = 0

    for start in range(
        0, len(ranked), verification_batch_size
    ):

        batch = ranked[
            start:start + verification_batch_size
        ]

        images = [
            item["_verification_image"]
            for item in batch
        ]

        verification = relevance_engine.score_batch_cached(
            images,
            query,
            batch_size=verification_batch_size,
        )

        scores = verification["scores"]

        if len(scores) != len(batch):
            raise RuntimeError(
                "External relevance score count mismatch."
            )

        cache_hits += verification.get("cache_hits", 0)
        inference_count += verification.get(
            "inference_count", 0
        )

        for item, score in zip(batch, scores):

            verified_count += 1

            score = float(score)

            if not np.isfinite(score):
                rejected_count += 1
                continue

            fusion = fuse_relevance(
                clip_similarity=max(
                    -1.0,
                    min(1.0, item["_semantic_similarity"]),
                ),
                blip_score=score,
                query_profile=profile,
                scene_evidence=None,
                blip_threshold=relevance_threshold,
            )

            print(
                "EXTERNAL CANDIDATE | "
                f"Title={item.get('title', 'Unknown')} | "
                f"VisualCLIP={item['_clip_similarity']:.6f} | "
                f"SemanticCLIP={item['_semantic_similarity']:.6f} | "
                f"BLIP={score:.6f} | "
                f"Hybrid={fusion['hybrid_score']:.6f} | "
                f"Accepted={fusion['accepted']} | "
                f"Reason={fusion['rejection_reason']}",
                flush=True,
            )

            import os

            if os.environ.get("VF_CAPTURE_EXTERNAL") == "1":

                import json
                import hashlib
                from pathlib import Path

                capture_dir = Path(
                    "calibration_output/external_candidates"
                )

                capture_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                capture_image = item["_verification_image"].convert("RGB")

                identity = hashlib.sha256(
                    str(capture_image.size).encode()
                    + capture_image.tobytes()
                    + query.encode("utf-8")
                ).hexdigest()

                image_path = capture_dir / f"{identity}.png"

                capture_image.save(image_path)

                metadata = {
                    "query": query,
                    "title": item.get("title", ""),
                    "provider": item.get("provider", ""),
                    "image_path": str(image_path),
                    "clip_similarity": float(
                        item["_clip_similarity"]
                    ),
                    "blip_score": score,
                    "hybrid_score": fusion["hybrid_score"],
                    "accepted": fusion["accepted"],
                }

                (capture_dir / f"{identity}.json").write_text(
                    json.dumps(
                        metadata,
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

            if not fusion["accepted"]:
                rejected_count += 1
                continue

            visual_checked += 1

            try:

                visual = visual_verifier.evaluate(
                    item["_verification_image"],
                    item["_verification_vector"],
                )

            except Exception as exc:

                visual_errors += 1
                rejected_count += 1

                print(
                    "VISUAL VERIFICATION ERROR | "
                    f"{item.get('title', 'Unknown')} | {exc}",
                    flush=True,
                )

                continue

            visual_detector_calls += int(
                visual["detector_invoked"]
            )

            print(
                "VISUAL VERIFICATION | "
                f"Title={item.get('title', 'Unknown')} | "
                f"Status={visual['status']} | "
                f"Margin={visual['visual_margin']} | "
                f"Detector={visual['detector_invoked']} | "
                f"Accepted={visual['accepted']}",
                flush=True,
            )

            if not visual["accepted"]:

                visual_rejected += 1
                rejected_count += 1

                continue

            result = {
                key: value
                for key, value in item.items()
                if key not in {
                    "_verification_image",
                    "_verification_vector",
                }
            }

            from search_rejection_policy import verify_direction

            direction = verify_direction(
                relevance_engine,
                item["_verification_image"],
                profile,
            )

            if not direction["accepted"]:
                rejected_count += 1
                print("EXTERNAL RELATIONSHIP REJECTED:",
                      direction, flush=True)
                continue

            result["_direction_verification"] = direction

            result["_visual_verification"] = visual

            result["_blip_score"] = score
            result["_hybrid_score"] = fusion["hybrid_score"]
            result["_relevance_threshold"] = relevance_threshold
            result["_relevance_verified"] = True

            accepted.append(result)

        if len(accepted) >= limit:
            break

    accepted.sort(
        key=lambda item: (
            -item["_hybrid_score"],
            -item["_blip_score"],
            -item["_clip_similarity"],
        )
    )

    print(
        "External relevance verification:",
        {
            "candidates": len(ranked),
            "verified": verified_count,
            "rejected": rejected_count,
            "accepted": len(accepted),
            "returned": min(len(accepted), limit),
            "cache_hits": cache_hits,
            "inference_count": inference_count,
            "visual_checked": visual_checked,
            "visual_rejected": visual_rejected,
            "visual_errors": visual_errors,
            "visual_detector_calls": visual_detector_calls,
        },
        flush=True,
    )

    return accepted[:limit]
