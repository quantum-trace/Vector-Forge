"""Compare candidate captions against reference image embeddings."""

import re
import numpy as np


def normalize_caption(caption):
    return " ".join(
        re.findall(r"\w+", caption.casefold())
    )


def cosine_similarity(first, second):

    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)

    if first.shape != second.shape:
        raise ValueError("Embedding dimensions do not match.")

    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Invalid embedding values.")

    denominator = np.linalg.norm(first) * np.linalg.norm(second)

    if denominator == 0:
        raise ValueError("Zero-length embedding.")

    return float(
        np.clip(
            np.dot(first, second) / denominator,
            -1.0,
            1.0,
        )
    )


def reconcile_captions(
    image_vector,
    primary_caption,
    refined_caption,
    embed_caption,
    tolerance=0.02,
):

    primary_score = cosine_similarity(
        image_vector,
        embed_caption(primary_caption),
    )

    result = {
        "caption": primary_caption,
        "source": "blip",
        "primary_score": primary_score,
        "refined_score": None,
        "alternate_caption": None,
    }

    if not refined_caption or not refined_caption.strip():
        return result

    if normalize_caption(refined_caption) == normalize_caption(primary_caption):
        return result

    refined_score = cosine_similarity(
        image_vector,
        embed_caption(refined_caption),
    )

    result["refined_score"] = refined_score

    if refined_score > primary_score + tolerance:

        result["caption"] = refined_caption
        result["source"] = "florence"
        result["alternate_caption"] = primary_caption

    elif refined_score >= primary_score - tolerance:

        result["alternate_caption"] = refined_caption

    return result
