"""Persistent image caption cache for relationship evidence."""

import hashlib
import sqlite3
import struct

from pathlib import Path
from functools import lru_cache
from threading import RLock
from time import perf_counter

from PIL import ImageOps


MODEL_NAME = "Salesforce/blip-image-captioning-base"

MODEL_VERSION = "blip-caption-base-greedy40-rgb-v1"

CACHE_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "visual_caption_cache.sqlite3"
)


def image_fingerprint(image):

    image = ImageOps.exif_transpose(image).convert("RGB")

    digest = hashlib.sha256()

    digest.update(
        struct.pack(">II", image.width, image.height)
    )

    digest.update(image.tobytes())

    return digest.hexdigest()


class VisualCaptionCache:

    def __init__(self, cache_path=CACHE_PATH):

        self.cache_path = Path(cache_path)

        self.cache_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.processor = None
        self.model = None
        self.lock = RLock()

        with sqlite3.connect(self.cache_path) as db:

            db.execute("PRAGMA journal_mode=WAL")

            db.execute("""
                CREATE TABLE IF NOT EXISTS captions (
                    fingerprint TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    PRIMARY KEY (
                        fingerprint,
                        model_version
                    )
                )
            """)

    def _load_model(self):

        import os

        offline = any(
            os.environ.get(key, "0").strip().lower()
            in {"1", "true", "yes", "on"}
            for key in (
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
            )
        )


        if self.model is not None:
            return

        from transformers import (
            BlipProcessor,
            BlipForConditionalGeneration,
        )

        self.processor = BlipProcessor.from_pretrained(
            MODEL_NAME,
            local_files_only=offline,
            use_fast=False,
        )

        self.model = (
            BlipForConditionalGeneration
            .from_pretrained(
                MODEL_NAME,
                local_files_only=offline,
            )
            .eval()
        )

    def get_caption(self, image):

        import os

        if os.environ.get("VF_LOW_MEMORY", "0") != "1":
            return self._get_caption_impl(image)

        with self.lock:

            try:
                return self._get_caption_impl(image)

            finally:

                if self.model is not None or self.processor is not None:

                    self.model = None
                    self.processor = None

                    import gc
                    gc.collect()

                    try:
                        import ctypes
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except (OSError, AttributeError):
                        pass

                    print(
                        "LOW MEMORY: Caption model released",
                        flush=True,
                    )

    def _get_caption_impl(self, image):


        started = perf_counter()

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        fingerprint = image_fingerprint(image)

        with self.lock:

            with sqlite3.connect(
                self.cache_path
            ) as db:

                row = db.execute(
                    """
                    SELECT caption
                    FROM captions
                    WHERE fingerprint = ?
                    AND model_version = ?
                    """,
                    (fingerprint, MODEL_VERSION),
                ).fetchone()

            if row is not None:

                return {
                    "caption": row[0],
                    "fingerprint": fingerprint,
                    "cache_hit": True,
                    "seconds": round(
                        perf_counter() - started, 6
                    ),
                }

            self._load_model()

            import torch

            inputs = self.processor(
                images=image,
                return_tensors="pt",
            )

            with torch.inference_mode():

                output = self.model.generate(
                    **inputs,
                    max_new_tokens=40,
                    do_sample=False,
                )

            caption = self.processor.decode(
                output[0],
                skip_special_tokens=True,
            ).strip()

            if not caption:
                raise RuntimeError(
                    "Empty generated caption"
                )

            with sqlite3.connect(
                self.cache_path
            ) as db:

                db.execute(
                    """
                    INSERT OR REPLACE INTO captions
                    VALUES (?, ?, ?)
                    """,
                    (
                        fingerprint,
                        MODEL_VERSION,
                        caption,
                    ),
                )

            return {
                "caption": caption,
                "fingerprint": fingerprint,
                "cache_hit": False,
                "seconds": round(
                    perf_counter() - started, 6
                ),
            }


@lru_cache(maxsize=1)
def get_visual_caption_cache():

    return VisualCaptionCache()
