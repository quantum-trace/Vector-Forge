import base64
import io
from pathlib import Path

import streamlit.components.v1 as components
from PIL import Image

_clipboard_component = components.declare_component(
    "vectorforge_clipboard",
    path=str(
        Path(__file__).resolve().parent
        / "clipboard_component"
    ),
)


def clipboard_image(key="clipboard_reference"):
    result = _clipboard_component(
        key=key,
        default=None,
    )

    if not result:
        return None

    data = result.get("image", "")

    if not data.startswith("data:image/"):
        return None

    header, encoded = data.split(",", 1)

    if ";base64" not in header:
        return None

    if len(encoded) > 14 * 1024 * 1024:
        raise ValueError("Clipboard image is too large.")

    raw = base64.b64decode(encoded, validate=True)

    if len(raw) > 10 * 1024 * 1024:
        raise ValueError("Clipboard image exceeds 10 MB.")

    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Clipboard image dimensions are too large.")

        image.verify()

    return {
        "bytes": raw,
        "timestamp": result.get("timestamp"),
    }
