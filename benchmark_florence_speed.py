import json
import time
import resource

from pathlib import Path
from collections import Counter

import torch

from PIL import Image, ImageOps

from transformers import (
    Florence2ForConditionalGeneration,
    Florence2Processor,
)

from directional_relationship_verifier import (
    verify_relationship,
)

from caption_relationship_extractor import (
    extract_relationships,
    get_nlp,
)

MODEL_ID = "florence-community/Florence-2-base"

ROOT = Path(
    "calibration_output/directional_benchmark"
)

data = json.loads(
    (ROOT / "benchmark_validated.json").read_text()
)

# Five images from different relationship categories.
indices = [0, 7, 11, 26, 43]

images = [
    data["images"][i]
    for i in indices
]

CONFIGS = [
    ("A", "<CAPTION>", 1, 64),
    ("B", "<CAPTION>", 3, 64),
    ("C", "<DETAILED_CAPTION>", 1, 128),
    ("D", "<DETAILED_CAPTION>", 3, 128),
]

print("LOADING FLORENCE-2...", flush=True)

started = time.perf_counter()

processor = Florence2Processor.from_pretrained(
    MODEL_ID,
    local_files_only=True,
    trust_remote_code=False,
    use_fast=False,
)

model = Florence2ForConditionalGeneration.from_pretrained(
    MODEL_ID,
    local_files_only=True,
    trust_remote_code=False,
    dtype=torch.float32,
    attn_implementation="eager",
).cpu().eval()

print(
    "MODEL LOAD SECONDS:",
    round(time.perf_counter() - started, 3),
    flush=True,
)

get_nlp()


def generate_caption(image, task, beams, tokens):

    started = time.perf_counter()

    inputs = processor(
        text=task,
        images=image,
        return_tensors="pt",
    )

    with torch.inference_mode():

        generated = model.generate(
            **inputs,
            max_new_tokens=tokens,
            num_beams=beams,
            do_sample=False,
        )

    caption = processor.batch_decode(
        generated,
        skip_special_tokens=True,
    )[0].strip()

    elapsed = time.perf_counter() - started

    return caption, elapsed


print("\nWARMING UP MODEL...", flush=True)

with Image.open(images[0]["image_path"]) as source:

    image = ImageOps.exif_transpose(
        source
    ).convert("RGB")

generate_caption(image, "<CAPTION>", 1, 32)

results = []

for name, task, beams, tokens in CONFIGS:

    print("\n" + "=" * 70, flush=True)

    print(
        "CONFIGURATION:", name,
        "| TASK:", task,
        "| BEAMS:", beams,
        "| TOKENS:", tokens,
        flush=True,
    )

    times = []
    metrics = Counter()

    for item in images:

        with Image.open(item["image_path"]) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        caption, elapsed = generate_caption(
            image, task, beams, tokens
        )

        times.append(elapsed)

        evidence = extract_relationships(caption)

        print("\nIMAGE:", item["image_id"])
        print("CAPTION:", caption)
        print("SECONDS:", round(elapsed, 3))
        print("EVIDENCE:", evidence)

        query_results = []

        for query in item["queries"]:

            result = verify_relationship(
                query["subject"],
                query["predicate"],
                query["object"],
                evidence,
            )

            predicted = result["confirmed"]
            truth = query["ground_truth"]

            if truth is True:

                metrics[
                    "TP" if predicted else "FN"
                ] += 1

            elif truth is False:

                metrics[
                    "FP" if predicted else "TN"
                ] += 1

            else:

                metrics["excluded"] += 1

            print(
                "QUERY:", query["query"],
                "| TRUTH:", truth,
                "| STATUS:", result["status"],
                flush=True,
            )

            query_results.append({
                "query": query["query"],
                "ground_truth": truth,
                "status": result["status"],
                "predicted": predicted,
            })

        results.append({
            "configuration": name,
            "image_id": item["image_id"],
            "caption": caption,
            "seconds": elapsed,
            "evidence": evidence,
            "queries": query_results,
        })

    tp = metrics["TP"]
    fp = metrics["FP"]
    fn = metrics["FN"]
    tn = metrics["TN"]

    precision = (
        tp / (tp + fp)
        if tp + fp else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else None
    )

    print("\n===== CONFIGURATION SUMMARY =====")

    print("CONFIGURATION:", name)
    print("AVERAGE SECONDS:", round(sum(times)/len(times), 3))
    print("MAXIMUM SECONDS:", round(max(times), 3))
    print("TP:", tp, "FP:", fp, "FN:", fn, "TN:", tn)
    print("PRECISION:", precision)
    print("RECALL:", recall)
    print("EXCLUDED:", metrics["excluded"], flush=True)

output = ROOT / "florence_speed_results.json"

output.write_text(
    json.dumps(results, indent=2)
)

print(
    "\nPEAK RAM MB:",
    round(
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024,
        2,
    ),
)

print("SAVED TO:", output)
print("\nFLORENCE SPEED BENCHMARK COMPLETE")
