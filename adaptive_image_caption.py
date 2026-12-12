"""Adaptive captioning for uploaded-image search."""

from visual_caption_cache import get_visual_caption_cache
from florence_caption_cache import get_florence_caption


def generate_adaptive_caption(image, refine=False):

    primary = get_visual_caption_cache().get_caption(image)

    caption = primary["caption"].strip()

    result = {
        "caption": caption,
        "primary_caption": caption,
        "refined_caption": None,
        "source": "blip",
        "refinement_error": None,
    }

    if not refine:
        return result

    try:

        refined = get_florence_caption(image)
        refined_caption = refined["caption"].strip()

        if refined_caption:

            result["refined_caption"] = refined_caption
            result["refinement_cache_hit"] = refined["cache_hit"]

    except Exception as exc:

        result["refinement_error"] = str(exc)

    return result
