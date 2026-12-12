"""Reusable image-text relevance verification for VectorForge."""

import math
import time

from PIL import Image, ImageOps

MODEL_ID = "Salesforce/blip-itm-base-coco"

# Experimental threshold from Benchmark V2.
# Not yet validated for production use.
DEFAULT_BLIP_THRESHOLD = 0.35


from threading import RLock

_SHARED_MODEL = None
_SHARED_PROCESSOR = None
_MODEL_LOCK = RLock()


class RelevanceEngine:

    def __init__(
        self,
        threshold=DEFAULT_BLIP_THRESHOLD,
        local_files_only=True,
    ):
        threshold = float(threshold)

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid relevance threshold")

        self.threshold = threshold
        self.local_files_only = local_files_only

        self.processor = None
        self.model = None
        self.torch = None

    def load(self):

        global _SHARED_MODEL, _SHARED_PROCESSOR

        if self.model is not None:
            return

        import torch

        with _MODEL_LOCK:

            if _SHARED_MODEL is None:

                from transformers import (
                    BlipProcessor,
                    BlipForImageTextRetrieval,
                )

                processor = BlipProcessor.from_pretrained(
                    MODEL_ID,
                    use_fast=False,
                    local_files_only=self.local_files_only,
                )

                model = BlipForImageTextRetrieval.from_pretrained(
                    MODEL_ID,
                    local_files_only=self.local_files_only,
                )

                model.to("cpu")
                model.eval()

                _SHARED_PROCESSOR = processor
                _SHARED_MODEL = model

                print(
                    "BLIP ITM: Shared model loaded",
                    flush=True,
                )

            else:

                print(
                    "BLIP ITM: Reusing shared model",
                    flush=True,
                )

            self.processor = _SHARED_PROCESSOR
            self.model = _SHARED_MODEL
            self.torch = torch

    def score(self, image, query):

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL image")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        self.load()

        image = ImageOps.exif_transpose(image).convert("RGB")

        inputs = self.processor(
            images=image,
            text=query.strip(),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=35,
        )

        with self.torch.inference_mode():

            output = self.model(**inputs)

            probabilities = self.torch.softmax(
                output.itm_score.float(),
                dim=-1,
            )

        score = float(probabilities[0, 1].item())

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid BLIP relevance score")

        return score

    def evaluate(self, image, query):

        started = time.perf_counter()

        score = self.score(image, query)

        return {
            "query": query.strip(),
            "blip_score": score,
            "threshold": self.threshold,
            "accepted": score >= self.threshold,
            "seconds": time.perf_counter() - started,
        }

    def score_batch(self, images, query, batch_size=2):
        """Score multiple images against the same text query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Invalid batch size")

        images = list(images)

        if not images:
            return []

        if not all(
            isinstance(image, Image.Image)
            for image in images
        ):
            raise TypeError("Expected PIL images")

        self.load()

        scores = []

        for start in range(0, len(images), batch_size):

            chunk = images[start:start + batch_size]

            prepared = [
                ImageOps.exif_transpose(image).convert("RGB")
                for image in chunk
            ]

            inputs = self.processor(
                images=prepared,
                text=[query.strip()] * len(prepared),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=35,
            )

            with self.torch.inference_mode():

                output = self.model(**inputs)

                probabilities = self.torch.softmax(
                    output.itm_score.float(),
                    dim=-1,
                )

            batch_scores = probabilities[:, 1].tolist()

            if len(batch_scores) != len(chunk):
                raise RuntimeError("Batch output size mismatch")

            for score in batch_scores:

                score = float(score)

                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Invalid BLIP score")

                scores.append(score)

        return scores

    def score_batch_cached(self, images, query, batch_size=2):
        """Score images using persistent relevance caching."""

        from relevance_cache import (
            connect_cache,
            normalize_query,
            image_fingerprint,
            get_score,
            save_score,
        )

        query = normalize_query(query)
        images = list(images)

        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Invalid batch size")

        if not all(
            isinstance(image, Image.Image)
            for image in images
        ):
            raise TypeError("Expected PIL images")

        started = time.perf_counter()

        scores = [None] * len(images)

        cache_hits = 0
        cache_misses = 0

        pending = {}

        conn = connect_cache()

        try:

            for index, image in enumerate(images):

                fingerprint = image_fingerprint(image)

                cached_score = get_score(
                    conn,
                    fingerprint,
                    query,
                )

                if cached_score is not None:

                    scores[index] = cached_score
                    cache_hits += 1

                else:

                    cache_misses += 1

                    if fingerprint not in pending:

                        pending[fingerprint] = {
                            "image": image,
                            "indices": [],
                        }

                    pending[fingerprint]["indices"].append(
                        index
                    )

            if pending:

                fingerprints = list(pending)

                missing_images = [
                    pending[key]["image"]
                    for key in fingerprints
                ]

                import os

                if os.environ.get("VF_FAST_BLIP", "0") == "1":

                    from blip_fast_inference import score_batch_fast

                    calculated_scores = score_batch_fast(
                        self,
                        missing_images,
                        query,
                        batch_size=batch_size,
                    )

                else:

                    calculated_scores = self.score_batch(
                        missing_images,
                        query,
                        batch_size=batch_size,
                    )

                for fingerprint, score in zip(
                    fingerprints,
                    calculated_scores,
                ):

                    save_score(
                        conn,
                        fingerprint,
                        query,
                        score,
                    )

                    for index in pending[fingerprint]["indices"]:

                        scores[index] = score

        finally:

            conn.close()

        if any(score is None for score in scores):
            raise RuntimeError("Missing relevance score")

        return {
            "scores": scores,
            "image_count": len(images),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "inference_count": len(pending),
            "seconds": time.perf_counter() - started,
        }
