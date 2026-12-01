"""Persistent full-precision BLIP visual feature cache."""

import os
import re
import tempfile
from pathlib import Path

import numpy as np

from relevance_cache import image_fingerprint

PROJECT = Path(__file__).resolve().parent

MODEL_VERSION = (
    "blip-itm-base-coco-transformers4571-fp32-v1"
)

CACHE_DIR = (
    PROJECT
    / "data"
    / "blip_visual_features"
    / MODEL_VERSION
)

EXPECTED_SHAPE = (577, 768)
EXPECTED_DTYPE = np.dtype("float32")


def feature_path(fingerprint):

    if not re.fullmatch(
        r"[0-9a-f]{64}", fingerprint
    ):
        raise ValueError("Invalid fingerprint")

    return (
        CACHE_DIR
        / fingerprint[:2]
        / f"{fingerprint}.npy"
    )


def validate_feature(feature):

    if not isinstance(feature, np.ndarray):
        raise TypeError("Expected NumPy array")

    if feature.shape != EXPECTED_SHAPE:
        raise ValueError("Invalid feature shape")

    if feature.dtype != EXPECTED_DTYPE:
        raise ValueError("Invalid feature dtype")

    if not np.isfinite(feature).all():
        raise ValueError("Non-finite feature values")

    return feature


def load_feature(fingerprint):

    path = feature_path(fingerprint)

    if not path.is_file():
        return None

    try:

        feature = np.load(
            path,
            allow_pickle=False
        )

        return validate_feature(feature)

    except (OSError, ValueError, EOFError):

        return None


def save_feature(fingerprint, feature):

    feature = validate_feature(feature)

    path = feature_path(fingerprint)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            suffix=".tmp",
            delete=False
        ) as temporary:

            temporary_path = Path(
                temporary.name
            )

            np.save(
                temporary,
                feature,
                allow_pickle=False
            )

            temporary.flush()
            os.fsync(temporary.fileno())

        os.replace(temporary_path, path)

    finally:

        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True
            )

    return path


def cache_stats():

    files = list(
        CACHE_DIR.glob("*/*.npy")
    )

    total_bytes = sum(
        path.stat().st_size
        for path in files
    )

    return {
        "model_version": MODEL_VERSION,
        "cached_files": len(files),
        "storage_bytes": total_bytes,
        "storage_gib": round(
            total_bytes / 1024**3, 4
        ),
    }
