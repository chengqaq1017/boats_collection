"""离线加载训练权重并对单张民用船舶图像执行五分类推理。"""
import argparse

import torch
from PIL import Image

from .config import CLASS_CN, CLASS_TO_IDX
from .dataset import transform
from .models import build_model


def load_model(path, device):
    """离线加载 checkpoint（不联网下载预训练权重），返回 (model.eval(), 有序英文类别列表)。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["class_to_idx"] != CLASS_TO_IDX:
        raise ValueError("Unexpected labels")
    model = build_model(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    labels = sorted(CLASS_TO_IDX, key=checkpoint["class_to_idx"].get)
    return model.to(device).eval(), labels


@torch.inference_mode()
def predict(model, labels, path):
    """对单张图像执行预处理与前向推理，返回 {类别英文名: softmax概率} 字典。"""
    with Image.open(path) as image:
        batch = transform()(image.convert("RGB")).unsqueeze(0)
    probs = model(batch.to(next(model.parameters()).device)).softmax(1)[0]
    return {label: p for label, p in zip(labels, probs.tolist(), strict=True)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="加载 best.pth 对单张船舶图像输出五类预测概率（降序）")
    parser.add_argument("checkpoint", help="训练权重文件路径（如 checkpoints/v1_exp3_mobilenet_v2/best.pth）")
    parser.add_argument("image", help="待预测图像路径（如 data/full_v1/val/tanker/tanker_0001.jpg）")
    args = parser.parse_args()
    model, labels = load_model(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    scores = predict(model, labels, args.image)
    for name in sorted(scores, key=scores.get, reverse=True):
        print(f"{CLASS_CN[name]} ({name}): {scores[name]:.2%}")
