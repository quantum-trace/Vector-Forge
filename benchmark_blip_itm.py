"""Benchmark BLIP image-text matching against manually labelled candidates."""

import torch
from transformers import BlipForImageTextRetrieval, BlipProcessor

MODEL_ID = "Salesforce/blip-itm-base-coco"


def load_itm_model():
    """Load BLIP ITM on CPU for isolated relevance evaluation."""
    processor = BlipProcessor.from_pretrained(MODEL_ID)
    model = BlipForImageTextRetrieval.from_pretrained(MODEL_ID)
    model.eval()
    model.to("cpu")
    return processor, model


if __name__ == "__main__":
    print("Loading BLIP ITM:", MODEL_ID)
    processor, model = load_itm_model()
    print("BLIP ITM loaded successfully.")
    print("Device: CPU")
    print("Processor:", type(processor).__name__)
    print("Model:", type(model).__name__)
