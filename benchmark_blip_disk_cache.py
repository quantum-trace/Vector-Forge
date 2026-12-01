import time
import tempfile
import blip_feature_cache as cache

temporary_cache = tempfile.TemporaryDirectory()
cache.CACHE_DIR = __import__('pathlib').Path(temporary_cache.name)
import statistics
import resource
from pathlib import Path

import torch
from PIL import Image, ImageOps
from relevance_engine import RelevanceEngine

torch.set_num_threads(12)
torch.set_num_interop_threads(1)

prefixes = [
    "1943725b",
    "de11be63",
    "64c4ea49",
    "22e039c3",
    "181b4237",
    "6d2c01b6",
    "046dbbbd",
    "41847d5e",
]

images = []

for prefix in prefixes:
    path = next(
        Path("images").glob(
            f"external_{prefix}*.jpg"
        )
    )

    with Image.open(path) as source:
        images.append(
            ImageOps.exif_transpose(
                source
            ).convert("RGB")
        )

engine = RelevanceEngine(
    local_files_only=True
)

engine.load()

model = engine.model
processor = engine.processor

queries = [
    "a dog barking",
    "a cat",
    "a person riding a bicycle",
    "a cat on a sofa",
    "a sofa on a cat",
]

print("===== WARMUP =====", flush=True)

engine.score_batch(
    images[:2],
    queries[0],
    batch_size=2
)

print("===== PRECOMPUTING FEATURES =====")

features = []

started = time.perf_counter()

with torch.inference_mode():

    for start in range(0, len(images), 2):

        inputs = processor(
            images=images[start:start+2],
            return_tensors="pt"
        )

        output = model.vision_model(
            pixel_values=inputs["pixel_values"],
            interpolate_pos_encoding=False
        )

        features.append(
            output.last_hidden_state
        )

encoding_seconds = time.perf_counter() - started

feature_bytes = sum(
    x.numel() * x.element_size()
    for x in features
)

print("Feature shape:", features[0].shape)
print("Feature dtype:", features[0].dtype)
print("Encoding seconds:", encoding_seconds)
print("Bytes per image:", feature_bytes / len(images))

print(
    "Estimated storage for 1711 images (GiB):",
    round(
        feature_bytes / len(images)
        * 1711 / 1024**3,
        3
    )
)

def cached_score(query):

    scores = []

    with torch.inference_mode():

        for image_embeds in features:

            count = image_embeds.shape[0]

            inputs = processor.tokenizer(
                [query.strip()] * count,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=35
            )

            image_atts = torch.ones(
                image_embeds.size()[:-1],
                dtype=torch.long
            )

            output = model.text_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts
            )

            logits = model.itm_head(
                output.last_hidden_state[:, 0, :]
            )

            probabilities = torch.softmax(
                logits.float(),
                dim=-1
            )

            scores.extend(
                probabilities[:, 1].tolist()
            )

    return scores


print("===== SAVING REAL FEATURES TO DISK =====")

fingerprints = [
    cache.image_fingerprint(image)
    for image in images
]

started = time.perf_counter()

index = 0

for batch in features:
    for feature in batch:
        cache.save_feature(
            fingerprints[index],
            feature.cpu().numpy()
        )
        index += 1

print(
    "Disk write seconds:",
    time.perf_counter() - started
)

print("Cache statistics:", cache.cache_stats())

features.clear()

def disk_cached_score(query):

    features.clear()

    for start in range(0, len(fingerprints), 2):

        arrays = []

        for fingerprint in fingerprints[start:start+2]:

            feature = cache.load_feature(fingerprint)

            if feature is None:
                raise RuntimeError("Missing cached feature")

            arrays.append(torch.from_numpy(feature))

        features.append(torch.stack(arrays))

    scores = cached_score(query)

    features.clear()

    return scores

disk_cached_score(queries[0])


normal_times = []
cached_times = []
differences = []
matched = 0
total = 0

for query in queries:

    started = time.perf_counter()

    normal = engine.score_batch(
        images,
        query,
        batch_size=2
    )

    normal_seconds = time.perf_counter() - started

    started = time.perf_counter()

    cached = disk_cached_score(query)

    cached_seconds = time.perf_counter() - started

    assert len(normal) == len(cached) == len(images)

    difference = max(
        abs(a-b)
        for a, b in zip(normal, cached)
    )

    matches = sum(
        (a >= engine.threshold) ==
        (b >= engine.threshold)
        for a, b in zip(normal, cached)
    )

    matched += matches
    total += len(normal)

    normal_times.append(normal_seconds)
    cached_times.append(cached_seconds)
    differences.append(difference)

    print({
        "query": query,
        "normal_seconds": round(normal_seconds, 4),
        "cached_seconds": round(cached_seconds, 4),
        "speedup": round(
            normal_seconds / cached_seconds, 3
        ),
        "max_score_difference": difference,
        "decisions_matched": matches,
        "total_decisions": len(normal)
    }, flush=True)

normal_median = statistics.median(normal_times)
cached_median = statistics.median(cached_times)

print("\n===== FINAL RESULTS =====")

print("Normal median:", normal_median)
print("Cached median:", cached_median)
print("Speedup:", normal_median / cached_median)
print("Maximum score difference:", max(differences))
print("Matching decisions:", f"{matched}/{total}")
print("Estimated normal 40 images:", normal_median * 5)
print("Estimated cached 40 images:", cached_median * 5)

print(
    "Peak RAM MiB:",
    resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024
)
