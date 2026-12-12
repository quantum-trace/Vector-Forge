"""Local-first adaptive hybrid text image retrieval."""

import math
import time

from PIL import Image, ImageOps

from fingerprint_cache import resolve_image_path
from relevance_engine import RelevanceEngine
from adaptive_relevance import verify_candidates
from incremental_grouping import IncrementalResultGrouper
from scene_query_profile import profile_query
from scene_graph_engine import get_scene_graph_engine
from scene_object_detector import get_scene_object_detector


DEFAULT_CANDIDATE_BUDGET = 40
DEFAULT_BATCH_SIZE = 2
DEFAULT_BLIP_THRESHOLD = 0.35

# Experimental image-to-image similarity floor.
DEFAULT_VISUAL_FLOOR = 0.50


class LocalHybridSearch:

    def __init__(self):

        self.relevance_engine = RelevanceEngine(
            threshold=DEFAULT_BLIP_THRESHOLD,
            local_files_only=False,
        )

    def search(
        self,
        query,
        vector,
        db,
        mapping,
        target=8,
        max_candidates=DEFAULT_CANDIDATE_BUDGET,
        batch_size=DEFAULT_BATCH_SIZE,
        threshold=DEFAULT_BLIP_THRESHOLD,
        clip_model=None,
        clip_tokenizer=None,
        semantic_vector=None,
        visual_weight=0.60,
    ):

        started = time.perf_counter()

        query = query.strip()

        if not query:
            raise ValueError("Search query is empty")

        if target < 1 or max_candidates < 1:
            raise ValueError("Invalid search limits")

        profile = profile_query(query)

        visual_verifier = None

        if (clip_model is None) != (clip_tokenizer is None):

            raise ValueError(
                "CLIP model and tokenizer must be supplied together"
            )

        if clip_model is not None:

            from visual_verification import VisualVerifier

            visual_verifier = VisualVerifier(
                profile,
                clip_model,
                clip_tokenizer,
            )

        id_to_key = {
            int(image_id): key
            for key, image_id in mapping.items()
        }

        visual_scores = {}
        semantic_scores = {}
        visual_rejected = 0

        retrieval_started = time.perf_counter()

        raw_results = db.search(
            vector,
            k=min(len(mapping), max_candidates),
        ) if mapping else []

        if semantic_vector is not None and mapping:
            import numpy as np

            if not 0 <= visual_weight <= 1:
                raise ValueError("Invalid visual weight")

            semantic_results = db.search(
                semantic_vector,
                k=min(len(mapping), max_candidates),
            )

            candidate_ids = {
                int(item[0])
                for item in list(raw_results) + list(semantic_results)
            }

            def normalize(value):
                value = np.asarray(
                    value, dtype=np.float32
                ).reshape(-1)

                norm = np.linalg.norm(value)

                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Invalid embedding")

                return value / norm

            visual_query = normalize(vector)
            semantic_query = normalize(semantic_vector)

            combined_results = []

            for image_id in candidate_ids:
                stored = db.get(image_id)

                if stored is None:
                    continue

                stored = normalize(stored)

                visual_distance = float(np.clip(
                    1.0 - np.dot(visual_query, stored),
                    0.0, 2.0
                ))

                semantic_distance = float(np.clip(
                    1.0 - np.dot(semantic_query, stored),
                    0.0, 2.0
                ))

                visual_similarity = 1.0 - visual_distance
                semantic_similarity = 1.0 - semantic_distance

                if visual_similarity < DEFAULT_VISUAL_FLOOR:
                    visual_rejected += 1
                    continue

                visual_scores[image_id] = visual_similarity
                semantic_scores[image_id] = semantic_similarity

                combined_distance = (
                    visual_weight * visual_distance
                    + (1.0 - visual_weight) * semantic_distance
                )

                combined_results.append(
                    (image_id, combined_distance)
                )

            raw_results = sorted(
                combined_results,
                key=lambda item: (item[1], item[0]),
            )[:max_candidates]

        retrieval_seconds = (
            time.perf_counter() - retrieval_started
        )

        candidates = []
        skipped = []
        seen_ids = set()

        for result in raw_results:

            image_id = int(result[0])
            distance = float(result[1])

            if image_id in seen_ids:
                continue

            seen_ids.add(image_id)

            if not math.isfinite(distance):
                continue

            if not 0 <= distance <= 2.000001:
                continue

            key = id_to_key.get(image_id)

            if key is None:
                continue

            try:

                path = resolve_image_path(key)

                with Image.open(path) as source:

                    image = ImageOps.exif_transpose(
                        source
                    ).convert("RGB").copy()

            except Exception as exc:

                skipped.append({
                    "image_id": image_id,
                    "image_key": key,
                    "error": str(exc),
                })

                continue

            candidates.append({
                "image_id": image_id,
                "image_key": key,
                "distance": min(distance, 2.0),
                "clip_similarity": semantic_scores.get(
                    image_id, 1.0 - distance
                ),
                "visual_similarity": visual_scores.get(image_id),
                "image": image,
            })

        candidates.sort(
            key=lambda item: item["distance"]
        )

        scene_engine = (
            get_scene_graph_engine()
            if profile["scene_supported"]
            else None
        )

        def graph_provider(candidate):

            if scene_engine is None:
                return None

            return scene_engine.get_normalized_graph(
                candidate["image_key"]
            )

        def detection_provider(candidate):

            detector = get_scene_object_detector()

            return detector.detect(
                candidate["image"]
            )

        stored_vector_reads = 0

        def visual_provider(candidate):

            nonlocal stored_vector_reads

            if not visual_verifier.prompts["enabled"]:

                return visual_verifier.evaluate(
                    candidate["image"],
                    None,
                )

            stored_vector = db.get(
                candidate["image_id"]
            )

            stored_vector_reads += 1

            if stored_vector is None:

                raise ValueError(
                    "Stored CLIP embedding unavailable"
                )

            return visual_verifier.evaluate(
                candidate["image"],
                stored_vector,
            )

        with IncrementalResultGrouper(
            mapping,
            db=db,
            limit=max_candidates,
        ) as grouper:

            report = verify_candidates(
                candidates,
                query,
                engine=self.relevance_engine,
                target=target,
                max_candidates=max_candidates,
                batch_size=batch_size,
                threshold=threshold,
                group_fn=grouper,
                query_profile=profile,
                graph_provider=graph_provider,
                detection_provider=detection_provider,
                visual_provider=(
                    visual_provider
                    if visual_verifier is not None
                    else None
                ),
            )

            grouping_stats = grouper.stats()

        report["stored_vector_reads"] = stored_vector_reads

        report["visual_verification_enabled"] = bool(
            visual_verifier is not None
            and visual_verifier.prompts["enabled"]
        )

        report["visual_similarity_rejected"] = visual_rejected
        report["visual_similarity_floor"] = (
            DEFAULT_VISUAL_FLOOR
            if semantic_vector is not None
            else None
        )

        report["query"] = query
        report["query_profile"] = profile
        report["grouping_stats"] = grouping_stats

        report["retrieved_candidates"] = len(
            raw_results
        )

        report["skipped_images"] = skipped
        report["retrieval_seconds"] = retrieval_seconds

        report["total_seconds"] = (
            time.perf_counter() - started
        )

        return report
