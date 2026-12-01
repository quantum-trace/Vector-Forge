from pathlib import Path
import json
import platform

import numpy as np
import open_clip
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "datasets" / "coco"
IMAGE_DIR = DATA_DIR / "images"
MANIFEST = DATA_DIR / "download_manifest.json"
OUTPUT_DIR = Path(__file__).resolve().parent

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
BATCH_SIZE = 32
DEVICE = "cpu"
DIMENSION = 512


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with MANIFEST.open() as f:
        manifest = json.load(f)

    # Sorting gives every run the same image order and IDs.
    entries = sorted(manifest.items())

    torch.set_num_threads(6)

    print(f"Manifest images: {len(entries)}")
    print(f"Loading {MODEL_NAME} ({PRETRAINED}) on {DEVICE}...")

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=PRETRAINED,
        device=DEVICE,
    )
    model.eval()

    all_embeddings = []
    metadata = []
    failures = []

    with torch.inference_mode():
        for start in range(0, len(entries), BATCH_SIZE):
            batch_entries = entries[start:start + BATCH_SIZE]
            tensors = []
            batch_metadata = []

            for filename, details in batch_entries:
                path = IMAGE_DIR / filename

                try:
                    with Image.open(path) as image:
                        tensor = preprocess(image.convert("RGB"))

                    tensors.append(tensor)
                    batch_metadata.append({
                        "id": int(Path(filename).stem),
                        "filename": filename,
                        "original_file_name": details.get(
                            "original_file_name", filename
                        ),
                        "source_url": details.get("source_url"),
                    })
                except Exception as exc:
                    failures.append({
                        "filename": filename,
                        "error": str(exc),
                    })

            if tensors:
                inputs = torch.stack(tensors).to(DEVICE)
                vectors = model.encode_image(inputs)
                vectors = vectors / vectors.norm(
                    dim=-1, keepdim=True
                ).clamp_min(1e-12)

                vectors = vectors.cpu().numpy().astype(
                    np.float32, copy=False
                )

                if vectors.shape[1] != DIMENSION:
                    raise RuntimeError(
                        f"Expected {DIMENSION} dimensions, "
                        f"got {vectors.shape[1]}"
                    )

                all_embeddings.append(vectors)
                metadata.extend(batch_metadata)

            processed = min(start + BATCH_SIZE, len(entries))
            print(
                f"Progress: {processed}/{len(entries)} | "
                f"Embedded: {len(metadata)} | "
                f"Failed: {len(failures)}"
            )

    if not all_embeddings:
        raise RuntimeError("No embeddings were generated.")

    embeddings = np.concatenate(all_embeddings, axis=0)

    # Save through temporary files so incomplete output isn't mistaken
    # for a completed dataset.
    embedding_path = OUTPUT_DIR / "embeddings.npy"
    with (OUTPUT_DIR / "embeddings.npy.tmp").open("wb") as f:
        np.save(f, embeddings)
    (OUTPUT_DIR / "embeddings.npy.tmp").replace(embedding_path)

    metadata_path = OUTPUT_DIR / "metadata.json"
    metadata_tmp = OUTPUT_DIR / "metadata.json.tmp"
    metadata_tmp.write_text(json.dumps(metadata, indent=2) + "\n")
    metadata_tmp.replace(metadata_path)

    config = {
        "dataset": "COCO manifest-tracked image subset",
        "manifest": "datasets/coco/download_manifest.json",
        "model": MODEL_NAME,
        "pretrained": PRETRAINED,
        "device": DEVICE,
        "dimension": DIMENSION,
        "metric": "cosine",
        "normalized": True,
        "batch_size": BATCH_SIZE,
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "open_clip_version": getattr(
            open_clip, "__version__", "unknown"
        ),
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "requested_images": len(entries),
        "embedded_images": len(metadata),
        "failed_images": len(failures),
        "embedding_dtype": str(embeddings.dtype),
        "embedding_shape": list(embeddings.shape),
        "failures": failures,
    }

    config_path = OUTPUT_DIR / "config.json"
    config_tmp = OUTPUT_DIR / "config.json.tmp"
    config_tmp.write_text(json.dumps(config, indent=2) + "\n")
    config_tmp.replace(config_path)

    print("\nEmbedding generation complete.")
    print("Shape:", embeddings.shape)
    print("Dtype:", embeddings.dtype)
    print("Failed images:", len(failures))
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
