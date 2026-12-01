"""CPU-based object detection for scene verification."""

import time
from functools import lru_cache

MODEL_VERSION = "ssdlite320-mobilenet-v3-coco-v1"
DEFAULT_CONFIDENCE = 0.30


class SceneObjectDetector:

    def __init__(self):
        self.model = None
        self.transform = None
        self.categories = None

    def load(self):

        if self.model is not None:
            return

        from torchvision.models.detection import (
            ssdlite320_mobilenet_v3_large,
            SSDLite320_MobileNet_V3_Large_Weights,
        )

        weights = (
            SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        )

        self.model = ssdlite320_mobilenet_v3_large(
            weights=weights
        ).cpu().eval()

        self.transform = weights.transforms()
        self.categories = weights.meta["categories"]

    def supports_category(self, category):

        self.load()

        return category in self.categories and category not in {
            "__background__", "N/A"
        }

    def detect(self, image, confidence=DEFAULT_CONFIDENCE):

        if not 0 <= confidence <= 1:
            raise ValueError("Invalid confidence threshold")

        import torch

        self.load()

        image = image.convert("RGB")
        tensor = self.transform(image)

        start = time.perf_counter()

        with torch.inference_mode():
            output = self.model([tensor])[0]

        detections = []

        for box, label, score in zip(
            output["boxes"],
            output["labels"],
            output["scores"],
        ):

            score = float(score)

            if score < confidence:
                continue

            x1, y1, x2, y2 = map(float, box)

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "detection_id": len(detections) + 1,
                "category": self.categories[int(label)],
                "confidence": score,
                "bbox": {
                    "x": x1,
                    "y": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                },
            })

        return {
            "model_version": MODEL_VERSION,
            "confidence_threshold": confidence,
            "image_width": image.width,
            "image_height": image.height,
            "detections": detections,
            "inference_seconds": (
                time.perf_counter() - start
            ),
        }


@lru_cache(maxsize=1)
def get_scene_object_detector():

    return SceneObjectDetector()
