"""Independent Florence-2 captioning with persistent caching."""

import gc
import sqlite3
import threading
import time

from pathlib import Path
from PIL import ImageOps
from visual_caption_cache import image_fingerprint

MODEL_NAME = "florence-community/Florence-2-base"
MODEL_VERSION = "florence-base-caption-greedy64-rgb-v1"

CACHE_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "florence_caption_cache.sqlite3"
)

_LOCK = threading.RLock()


def get_florence_caption(image):

    image = ImageOps.exif_transpose(image).convert("RGB")
    fingerprint = image_fingerprint(image)

    started = time.perf_counter()

    with _LOCK:

        CACHE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with sqlite3.connect(CACHE_PATH) as conn:

            conn.execute("""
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

            row = conn.execute("""
                SELECT caption FROM captions
                WHERE fingerprint = ?
                AND model_version = ?
            """, (
                fingerprint,
                MODEL_VERSION,
            )).fetchone()

        if row:

            return {
                "caption": row[0],
                "cache_hit": True,
                "seconds": time.perf_counter() - started,
                "model": MODEL_NAME,
            }

        import torch

        from transformers import (
            Florence2Processor,
            Florence2ForConditionalGeneration,
        )

        processor = None
        model = None
        inputs = None
        generated = None

        try:

            processor = Florence2Processor.from_pretrained(
                MODEL_NAME,
                local_files_only=True,
                trust_remote_code=False,
                use_fast=False,
            )

            model = Florence2ForConditionalGeneration.from_pretrained(
                MODEL_NAME,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
                attn_implementation="eager",
            ).cpu().eval()

            task = "<CAPTION>"

            inputs = processor(
                text=task,
                images=image,
                return_tensors="pt",
            )

            with torch.inference_mode():

                generated = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    num_beams=1,
                    do_sample=False,
                )

            decoded = processor.batch_decode(
                generated,
                skip_special_tokens=False,
            )[0]

            caption = processor.post_process_generation(
                decoded,
                task=task,
                image_size=(image.width, image.height),
            )[task].strip()

            if not caption:
                raise RuntimeError(
                    "Florence-2 returned an empty caption."
                )

            with sqlite3.connect(CACHE_PATH) as conn:

                conn.execute("""
                    INSERT OR REPLACE INTO captions
                    VALUES (?, ?, ?)
                """, (
                    fingerprint,
                    MODEL_VERSION,
                    caption,
                ))

            return {
                "caption": caption,
                "cache_hit": False,
                "seconds": time.perf_counter() - started,
                "model": MODEL_NAME,
            }

        finally:

            del model
            del processor
            del inputs
            del generated

            gc.collect()

            try:
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except (OSError, AttributeError):
                pass
