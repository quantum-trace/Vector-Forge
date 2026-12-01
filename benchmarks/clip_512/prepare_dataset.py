from pathlib import Path
import json
import struct

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261029
MAGIC = b"VFCB001\0"


def main():
    embeddings = np.load(HERE / "embeddings.npy")
    metadata = json.loads((HERE / "metadata.json").read_text())

    if embeddings.shape != (len(metadata), 512):
        raise RuntimeError("Embedding and metadata dimensions do not match.")

    if not np.isfinite(embeddings).all():
        raise RuntimeError("Non-finite embedding values detected.")

    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(len(metadata))

    query_indices = np.sort(permutation[:132])
    index_indices = np.sort(permutation[132:])

    index_vectors = np.asarray(
        embeddings[index_indices], dtype="<f4", order="C"
    )
    query_vectors = np.asarray(
        embeddings[query_indices], dtype="<f4", order="C"
    )

    index_ids = [int(metadata[i]["id"]) for i in index_indices]
    query_ids = [int(metadata[i]["id"]) for i in query_indices]

    if set(index_ids) & set(query_ids):
        raise RuntimeError("Index/query data leakage detected.")

    output = HERE / "clip_benchmark.bin"
    temporary = HERE / "clip_benchmark.bin.tmp"

    with temporary.open("wb") as f:
        f.write(struct.pack(
            "<8sIIII",
            MAGIC,
            512,
            len(index_ids),
            len(query_ids),
            SEED,
        ))

        for ids, vectors in (
            (index_ids, index_vectors),
            (query_ids, query_vectors),
        ):
            for image_id, vector in zip(ids, vectors):
                f.write(struct.pack("<Q", image_id))
                f.write(vector.tobytes())

    temporary.replace(output)

    config = {
        "dataset": "COCO 661-image subset",
        "seed": SEED,
        "dimension": 512,
        "index_count": len(index_ids),
        "query_count": len(query_ids),
        "index_query_overlap": 0,
        "index_ids": index_ids,
        "query_ids": query_ids,
        "binary_file": output.name,
        "binary_format": (
            "8-byte magic, four uint32 header fields, "
            "then uint64 image ID + 512 little-endian float32 "
            "values per index/query record"
        ),
    }

    config_path = HERE / "split_config.json"
    config_tmp = HERE / "split_config.json.tmp"
    config_tmp.write_text(json.dumps(config, indent=2) + "\n")
    config_tmp.replace(config_path)

    print("Dataset preparation complete.")
    print("Indexed images:", len(index_ids))
    print("Held-out queries:", len(query_ids))
    print("Overlap:", len(set(index_ids) & set(query_ids)))
    print("Binary size:", output.stat().st_size, "bytes")
    print("Output:", output)


if __name__ == "__main__":
    main()
