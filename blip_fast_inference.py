"""Full-precision cached BLIP inference."""

import math

import torch

from blip_feature_cache import (
    image_fingerprint,
    load_feature,
)


def score_batch_fast(
    engine,
    images,
    query,
    batch_size=2,
    stats=None,
):

    if not images:
        return []

    if batch_size < 1:
        raise ValueError("Invalid batch size")

    engine.load()

    if stats is None:
        stats = {}

    stats.setdefault("feature_hits", 0)
    stats.setdefault("feature_misses", 0)
    stats.setdefault("optimized_batches", 0)
    stats.setdefault("fallback_batches", 0)
    stats.setdefault("fallback_images", 0)

    scores = []

    for start in range(0, len(images), batch_size):

        batch = images[start:start + batch_size]

        try:

            arrays = []

            for image in batch:

                fingerprint = image_fingerprint(image)

                feature = load_feature(fingerprint)

                if feature is None:
                    stats["feature_misses"] += 1
                else:
                    stats["feature_hits"] += 1

                arrays.append(feature)

            if any(feature is None for feature in arrays):

                raise RuntimeError(
                    "Incomplete feature cache"
                )

            embeddings = torch.stack([
                torch.from_numpy(feature)
                for feature in arrays
            ])

            inputs = engine.processor.tokenizer(
                [query.strip()] * len(batch),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=35
            )

            image_atts = torch.ones(
                embeddings.size()[:-1],
                dtype=torch.long
            )

            with torch.inference_mode():

                output = engine.model.text_encoder(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    encoder_hidden_states=embeddings,
                    encoder_attention_mask=image_atts
                )

                logits = engine.model.itm_head(
                    output.last_hidden_state[:, 0, :]
                )

                probabilities = torch.softmax(
                    logits.float(),
                    dim=-1
                )[:, 1]

                batch_scores = probabilities.cpu().tolist()

            if len(batch_scores) != len(batch):

                raise ValueError(
                    "Incorrect score count"
                )

            if not all(
                math.isfinite(score)
                and 0.0 <= score <= 1.0
                for score in batch_scores
            ):

                raise ValueError(
                    "Invalid optimized scores"
                )

            stats["optimized_batches"] += 1

        except Exception:

            stats["fallback_batches"] += 1
            stats["fallback_images"] += len(batch)

            batch_scores = engine.score_batch(
                batch,
                query,
                batch_size=batch_size
            )

        scores.extend(batch_scores)

    return scores
