import argparse

import torch
from PIL import Image

from .config import CLASS_CN, CLASS_TO_IDX
from .dataset import transform
from .models import build_model


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["class_to_idx"] != CLASS_TO_IDX:
        raise ValueError("Unexpected labels")
    model = build_model(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    labels = sorted(CLASS_TO_IDX, key=checkpoint["class_to_idx"].get)
    return model.to(device).eval(), labels


@torch.inference_mode()
def predict(model, labels, path):
    with Image.open(path) as image:
        batch = transform()(image.convert("RGB")).unsqueeze(0)
    probs = model(batch.to(next(model.parameters()).device)).softmax(1)[0]
    return {label: p for label, p in zip(labels, probs.tolist(), strict=True)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("image")
    args = parser.parse_args()
    model, labels = load_model(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    scores = predict(model, labels, args.image)
    for name in sorted(scores, key=scores.get, reverse=True):
        print(f"{CLASS_CN[name]} ({name}): {scores[name]:.2%}")
