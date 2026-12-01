"""Collect and CLIP-rank candidates for the independent Benchmark V2."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import open_clip
import requests
import torch
from PIL import Image, ImageDraw

from external_retrieval import rank_external_candidates


ROOT = Path("calibration_output/benchmark_v2")
API_URL = "https://commons.wikimedia.org/w/api.php"
MODEL_NAME = "ViT-B-32"
CHECKPOINT = "laion2b_s34b_b79k"
USER_AGENT = "VectorForgeResearch/1.0 (semantic image retrieval benchmark)"

DISCOVERY = {
    1: ["dog swimming pool", "dog jumping into water", "dog diving into swimming pool"],
    2: ["mountain biking trail", "person riding bicycle mountain trail", "mountain bike rider"],
    3: ["car drifting race track", "red drift car corner", "automobile drifting competition"],
    4: ["chef chopping vegetables", "person cutting vegetables kitchen", "chef preparing vegetables cutting board"],
    5: ["golden retriever frisbee", "dog catching flying disc", "golden retriever playing frisbee"],
    6: ["horse jumping obstacle", "equestrian show jumping", "horse jumping over fence"],
    7: ["person surfing ocean wave", "surfer riding large wave", "surfing big wave"],
    8: ["basketball player dunking", "basketball slam dunk", "basketball player jumping toward hoop"],
    9: ["bird catching fish water", "bird fishing in water", "bird carrying fish"],
    10: ["train snowy mountains", "railway train winter mountain", "train travelling through snow"],
    11: ["person hiking dense forest", "hiker walking woodland trail", "hiking in forest"],
    12: ["helicopter flying over city", "helicopter urban skyline", "helicopter above buildings"],
    13: ["child flying kite beach", "kid flying kite seaside", "kite flying on beach"],
    14: ["construction worker excavator", "worker operating digger", "excavator construction site operator"],
    15: ["lion chasing zebra", "lion hunting zebra grassland", "lion running after zebra"],
    16: ["tennis player clay court", "person playing tennis clay", "clay court tennis match"],
    17: ["motorcycle racing track", "motorbike racing circuit", "motorcycle race corner"],
    18: ["waterfall rocky forest", "waterfall flowing rocks woodland", "forest waterfall landscape"],
    19: ["person painting landscape canvas", "artist painting landscape easel", "painter working on landscape painting"],
    20: ["red bus busy city street", "red city bus traffic", "urban red bus road"],
}


def fetch_thumbnail(url):
    response = requests.get(
        url, headers={"User-Agent": USER_AGENT}, timeout=25
    )
    response.raise_for_status()
    if not response.headers.get("Content-Type", "").lower().startswith("image/"):
        raise ValueError("Thumbnail URL did not return image data.")
    return response.content


def discover_candidates(query_id):
    candidates = []
    seen_urls = set()
    seen_titles = set()

    for phrase in DISCOVERY[query_id]:
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": phrase,
            "gsrnamespace": 6,
            "gsrlimit": 30,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size|mime",
            "iiurlwidth": 480,
            "format": "json",
        }

        response = requests.get(
            API_URL,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=25,
        )
        response.raise_for_status()

        pages = response.json().get("query", {}).get("pages", {})

        for page in pages.values():
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue

            info = info_list[0]
            title = page.get("title", "Untitled")
            image_url = info.get("url", "")
            thumbnail = info.get("thumburl") or image_url

            if not image_url or not thumbnail:
                continue

            normalized_url = image_url.split("?", 1)[0].casefold()
            normalized_title = title.casefold()

            if normalized_url in seen_urls or normalized_title in seen_titles:
                continue

            seen_urls.add(normalized_url)
            seen_titles.add(normalized_title)

            metadata = info.get("extmetadata", {})

            def meta(key):
                value = metadata.get(key, {})
                return value.get("value", "") if isinstance(value, dict) else ""

            candidates.append({
                "title": title,
                "thumbnail": thumbnail,
                "image_url": image_url,
                "source_url": info.get("descriptionurl", ""),
                "width": info.get("width"),
                "height": info.get("height"),
                "mime": info.get("mime", ""),
                "license": meta("LicenseShortName") or "Check source page",
                "artist": meta("Artist") or "Not specified",
                "attribution": meta("Attribution"),
                "discovery_phrase": phrase,
            })

    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-id", type=int, required=True)
    args = parser.parse_args()

    query_id = args.query_id
    if query_id not in range(1, 21):
        raise SystemExit("Query ID must be between 1 and 20.")

    queries = json.loads((ROOT / "queries.json").read_text())
    query_info = next(q for q in queries if q["id"] == query_id)

    output_dir = ROOT / "candidates" / f"query_{query_id:02d}"
    candidates_file = output_dir / "candidates.json"
    contact_file = output_dir / "contact_sheet.jpg"

    if candidates_file.exists() or contact_file.exists():
        raise SystemExit(f"STOP: output already exists for query {query_id}.")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Query:", query_info["query"])
    print("Discovering Wikimedia candidates...")

    candidates = discover_candidates(query_id)
    print("Unique candidates discovered:", len(candidates))

    if not candidates:
        raise SystemExit("No candidates found. No benchmark results were written.")

    print("Loading application-matched CLIP checkpoint...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=CHECKPOINT, device="cpu"
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)

    with torch.inference_mode():
        tokens = tokenizer([query_info["query"]])
        reference = model.encode_text(tokens)
        reference = reference / reference.norm(dim=-1, keepdim=True)

    print("Scoring candidates with CLIP...")
    ranked = rank_external_candidates(
        candidates,
        reference.squeeze(0).numpy(),
        model,
        preprocess,
        fetch_image=lambda item: fetch_thumbnail(item["thumbnail"]),
        limit=20,
        max_candidates=80,
    )

    if not ranked:
        raise SystemExit("No candidates could be scored. No results were written.")

    print("Successfully scored:", len(ranked))

    selected = ranked[:20]
    metadata = []

    columns = 4
    cell_w, cell_h = 320, 270
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)

    for index, item in enumerate(selected):
        image_bytes = fetch_thumbnail(item["thumbnail"])
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image.thumbnail((cell_w - 16, 185))

        x = (index % columns) * cell_w
        y = (index // columns) * cell_h
        sheet.paste(image, (x + (cell_w - image.width) // 2, y + 5))

        draw.text(
            (x + 8, y + 195),
            f"Rank {index + 1} | CLIP {item['_clip_similarity']:.4f}",
            fill="black",
        )
        draw.text(
            (x + 8, y + 218),
            item["title"].replace("File:", "")[:45],
            fill="black",
        )

        record = {
            key: value for key, value in item.items()
            if not key.startswith("_")
        }
        record.update({
            "rank": index + 1,
            "clip_similarity": item["_clip_similarity"],
            "label": "",
            "review_note": "",
        })
        metadata.append(record)

    # Refuse to overwrite either output.
    if candidates_file.exists() or contact_file.exists():
        raise SystemExit("STOP: an output appeared during collection.")

    sheet.save(contact_file, quality=90)
    candidates_file.write_text(json.dumps(metadata, indent=2))

    print("\nBenchmark collection complete.")
    print("Query ID:", query_id)
    print("Candidates saved:", len(metadata))
    print("Metadata:", candidates_file)
    print("Contact sheet:", contact_file)


if __name__ == "__main__":
    main()
