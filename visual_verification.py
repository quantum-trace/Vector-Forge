"""Query-aware contrastive visual verification."""

import math
import re

import numpy as np

from object_presence_verifier import verify_object_presence


DEFAULT_VISUAL_MARGIN = 0.05
DEFAULT_DETECTOR_CONFIDENCE = 0.50


MEDIA_PATTERN = re.compile(
    r"\b(posters?|fliers?|flyers?|advertisements?|"
    r"ads?|drawings?|illustrations?|paintings?|"
    r"cartoons?|sketch(?:es)?|logos?|text|"
    r"documents?|newspapers?|screenshots?|"
    r"comics?|memes?|artwork|art|graphics?)\b",
    re.IGNORECASE,
)


def build_visual_prompts(profile):

    query = profile.get("query", "").strip()

    result = {
        "enabled": False,
        "reason": None,
        "positive_prompts": [],
        "competing_prompts": [],
    }

    if MEDIA_PATTERN.search(query):

        result["reason"] = "intentional_media_query"

        return result

    if not profile.get("scene_supported"):

        result["reason"] = "unsupported_query"

        return result

    specification = profile.get("specification") or {}
    objects = specification.get("objects", {})

    if not objects:

        result["reason"] = "no_structured_objects"

        return result

    # Initial policy is limited to single-object queries.
    # Multi-object and counting constraints require
    # separate evidence and calibration.

    if len(objects) != 1 or specification.get(
        "count_constraints"
    ):

        result["reason"] = "complex_scene_fallback"

        return result

    obj = next(iter(objects.values()))

    name = obj["name"]

    positive = [
        f"a photograph of a {name}",
        f"a photograph of {query}",
    ]

    competing = [
        "a poster containing printed text",
        "a printed newspaper advertisement",
        "an image containing only written text",
        f"a drawing of a {name}",
    ]

    result.update({
        "enabled": True,
        "reason": "visual_verification_available",
        "positive_prompts": list(dict.fromkeys(positive)),
        "competing_prompts": competing,
    })

    return result


class VisualVerifier:

    def __init__(
        self,
        profile,
        model,
        tokenizer,
        margin_threshold=DEFAULT_VISUAL_MARGIN,
        detector_confidence=DEFAULT_DETECTOR_CONFIDENCE,
    ):

        if not math.isfinite(margin_threshold):
            raise ValueError("Invalid visual margin")

        if not 0 <= detector_confidence <= 1:
            raise ValueError("Invalid detector confidence")

        self.profile = profile
        self.model = model
        self.tokenizer = tokenizer
        self.margin_threshold = margin_threshold
        self.detector_confidence = detector_confidence

        self.prompts = build_visual_prompts(profile)

        self.text_vectors = None

    def prepare(self):

        if not self.prompts["enabled"]:
            return

        if self.text_vectors is not None:
            return

        import torch

        prompts = (
            self.prompts["positive_prompts"]
            + self.prompts["competing_prompts"]
        )

        device = next(self.model.parameters()).device

        with torch.inference_mode():

            vectors = self.model.encode_text(
                self.tokenizer(prompts).to(device)
            )

            vectors = vectors / vectors.norm(
                dim=-1,
                keepdim=True,
            )

        self.text_vectors = (
            vectors.float().cpu().numpy()
        )

    def evaluate(self, image, image_vector):

        result = {
            "accepted": True,
            "status": "not_required",
            "reason": self.prompts["reason"],
            "visual_margin": None,
            "positive_score": None,
            "competing_score": None,
            "detector_invoked": False,
            "object_evidence": None,
        }

        if not self.prompts["enabled"]:
            return result

        self.prepare()

        vector = np.asarray(
            image_vector,
            dtype=np.float32,
        ).reshape(-1)

        norm = np.linalg.norm(vector)

        if (
            not np.isfinite(vector).all()
            or norm <= 0
            or vector.size != self.text_vectors.shape[1]
        ):

            raise ValueError("Invalid image embedding")

        vector = vector / norm

        scores = self.text_vectors @ vector

        count = len(
            self.prompts["positive_prompts"]
        )

        positive = float(np.max(scores[:count]))
        competing = float(np.max(scores[count:]))

        margin = positive - competing

        result.update({
            "visual_margin": margin,
            "positive_score": positive,
            "competing_score": competing,
        })

        if margin >= self.margin_threshold:

            result["status"] = "contrastive_confirmed"
            result["reason"] = "strong_visual_margin"

            return result

        evidence = verify_object_presence(
            image,
            self.profile,
            confidence=self.detector_confidence,
        )

        result["object_evidence"] = evidence

        result["detector_invoked"] = evidence[
            "detector_invoked"
        ]

        status = evidence["status"]

        if status == "confirmed":

            result["status"] = "detector_confirmed"
            result["reason"] = "object_presence_confirmed"

        elif status == "unconfirmed":

            result["accepted"] = False
            result["status"] = "visual_unconfirmed"
            result["reason"] = "insufficient_visual_evidence"

        else:

            result["status"] = "semantic_fallback"
            result["reason"] = status

        return result
