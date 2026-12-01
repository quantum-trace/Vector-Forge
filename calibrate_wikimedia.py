"""Collect Wikimedia candidates and CLIP scores for calibration."""

import requests
import open_clip
import torch

from external_retrieval import rank_external_candidates
from io import BytesIO


QUERY = "a golden retriever catching a frisbee in a grassy park"

DISCOVERY_QUERIES = [
    "golden retriever",
    "dog playing frisbee",
    "frisbee dog",
    "golden retriever playing",
]

API_URL = "https://commons.wikimedia.org/w/api.php"


def fetch_thumbnail(url):
    response = requests.get(
        url,
        headers={"User-Agent": "VectorForgeImageSearch/1.0"},
        timeout=20,
    )
    response.raise_for_status()

    if not response.headers.get("Content-Type", "").lower().startswith("image/"):
        raise ValueError("Thumbnail URL did not return image data.")

    return response.content


candidates = []
seen_urls = set()

for discovery_query in DISCOVERY_QUERIES:
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": discovery_query,
        "gsrnamespace": 6,
        "gsrlimit": 20,
        "prop": "imageinfo",
        "iiprop": "url",
        "iiurlwidth": 480,
        "format": "json",
    }

    response = requests.get(
        API_URL,
        params=params,
        headers={"User-Agent": "VectorForgeImageSearch/1.0"},
        timeout=20,
    )
    response.raise_for_status()

    pages = response.json().get("query", {}).get("pages", {})

    for item in pages.values():
        info = item.get("imageinfo", [{}])[0]
        thumbnail = info.get("thumburl") or info.get("url")

        if not thumbnail or thumbnail in seen_urls:
            continue

        seen_urls.add(thumbnail)
        candidates.append({
            "title": item.get("title", "Untitled"),
            "thumbnail": thumbnail,
            "image_url": info.get("url", ""),
        })

print("Discovery queries:", len(DISCOVERY_QUERIES))
print("Unique Wikimedia candidates:", len(candidates))

if not candidates:
    raise SystemExit("No Wikimedia candidates found. Contact sheet was not created.")

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k",
    device="cpu",
)
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

with torch.no_grad():
    tokens = tokenizer([QUERY])
    reference = model.encode_text(tokens)
    reference = reference / reference.norm(dim=-1, keepdim=True)

ranked = rank_external_candidates(
    candidates,
    reference.squeeze(0).numpy(),
    model,
    preprocess,
    fetch_image=lambda item: fetch_thumbnail(item["thumbnail"]),
    limit=40,
    max_candidates=80,
)

print("\nRanked Wikimedia candidates:")
for index, item in enumerate(ranked, start=1):
    print(
        f"{index:2}. {item['title']} "
        f"| CLIP: {item['_clip_similarity']:.4f}"
    )

print("\nSuccessfully scored:", len(ranked))

if not ranked:
    raise SystemExit("No candidates could be scored. Contact sheet was not created.")

# Save a visual contact sheet for manual relevance labelling.
from pathlib import Path
from PIL import Image, ImageDraw
import json

output_dir = Path("calibration_output/query_5_dog_frisbee")
output_dir.mkdir(exist_ok=True)

selected = ranked[:20]
cell_w, cell_h = 320, 270
columns = 4
rows = (len(selected) + columns - 1) // columns

sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(sheet)
metadata = []

for index, item in enumerate(selected):
    try:
        image_bytes = fetch_thumbnail(item["thumbnail"])
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image.thumbnail((cell_w - 16, 190))

        x = (index % columns) * cell_w
        y = (index // columns) * cell_h

        sheet.paste(image, (x + 8, y + 8))
        title = item["title"].replace("File:", "")
        draw.text((x + 8, y + 205), f"#{index + 1} | {item['_clip_similarity']:.4f}", fill="black")
        draw.text((x + 8, y + 225), title[:45], fill="black")

        metadata.append({
            "rank": index + 1,
            "title": item["title"],
            "thumbnail": item["thumbnail"],
            "similarity": item["_clip_similarity"],
            "label": ""
        })
    except Exception as exc:
        print(f"Could not add candidate {index + 1}: {exc}")

sheet.save(output_dir / "contact_sheet.jpg", quality=90)
(output_dir / "candidates.json").write_text(
    json.dumps(metadata, indent=2)
)

print("Contact sheet:", output_dir / "contact_sheet.jpg")
print("Candidate metadata:", output_dir / "candidates.json")
