"""纯 PyTorch Hook 实现的 Grad-CAM：自动定位最后一层卷积，输出原图与热力图叠加对比。"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .config import CLASS_CN, IMAGE_SIZE
from .dataset import transform
from .predict import load_model
from .visualize import DPI, setup_font


def find_target_layer(model):
    """返回模型中最后一个卷积层（四个已注册模型的最后一层特征卷积）。"""
    layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if not layers:
        raise ValueError("模型中没有找到卷积层")
    return layers[-1]


def compute_gradcam(model, image, target_layer=None, class_idx=None):
    """对单张输入张量计算 Grad-CAM；返回 (cam[224,224] 已归一化, 目标类别索引, softmax 概率)。"""
    device = next(model.parameters()).device
    target_layer = target_layer or find_target_layer(model)
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.detach().to(device).float()
    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output

        def save_gradient(grad):
            gradients["value"] = grad
            return grad

        output.register_hook(save_gradient)

    handle = target_layer.register_forward_hook(forward_hook)
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            logits = model(image)
            if class_idx is None:
                class_idx = int(logits.detach().argmax(dim=1)[0])
            score = logits[0, class_idx]
            score.backward()
    finally:
        handle.remove()
    if "value" not in activations or "value" not in gradients:
        raise RuntimeError("未能获取卷积层激活或梯度")
    acts = activations["value"][0].detach()
    grads = gradients["value"][0].detach()
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=0))
    cam = cam.unsqueeze(0).unsqueeze(0)
    cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[0, 0]
    peak = float(cam.max())
    if peak > 0:
        cam = cam / peak
    probs = logits.detach().softmax(dim=1)[0]
    return cam.cpu(), int(class_idx), probs.cpu()


def gradcam_overlay(image_path, model, labels, target_layer=None, class_idx=None):
    """读取图片并生成 Grad-CAM 叠加图；返回 (原图RGB浮点数组, 叠加图浮点数组, 信息字典)。"""
    with Image.open(image_path) as raw:
        image = raw.convert("RGB")
    original = np.asarray(image, dtype=np.float32) / 255.0
    tensor = transform()(image)
    if target_layer is None:
        target_layer = find_target_layer(model)
    cam, target_idx, probs = compute_gradcam(model, tensor, target_layer, class_idx)
    height, width = original.shape[:2]
    cam_up = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(height, width),
                           mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = plt.get_cmap("jet")(cam_up)[..., :3]
    overlay = np.clip(0.55 * original + 0.45 * heat, 0.0, 1.0)
    pred_idx = int(probs.argmax())
    info = {
        "pred_label": labels[pred_idx],
        "pred_conf": float(probs[pred_idx]),
        "target_label": labels[target_idx],
        "target_conf": float(probs[target_idx]),
    }
    return original, overlay, info


def plot_gradcam(original, overlay, path, title=None, info=None, dpi=DPI):
    """输出左原图、右 Grad-CAM 叠加图的对比图（300 DPI）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()
    left = "原图" if cjk else "Original"
    right = "Grad-CAM 叠加" if cjk else "Grad-CAM overlay"
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2))
    axes[0].imshow(original)
    axes[0].set_title(left, fontsize=11)
    axes[1].imshow(overlay)
    axes[1].set_title(right, fontsize=11)
    for ax in axes:
        ax.axis("off")
    if info:
        true_name = info["pred_label"]
        if cjk:
            caption = (f"预测: {CLASS_CN[true_name]} ({true_name}) {info['pred_conf']:.1%}，"
                       f"目标类别: {CLASS_CN[info['target_label']]} ({info['target_label']})")
        else:
            caption = (f"Pred: {true_name} {info['pred_conf']:.1%} | "
                       f"Target: {info['target_label']}")
        title = f"{title}\n{caption}" if title else caption
    if title:
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="对 best.pth 和图片生成 Grad-CAM 原图/叠加对比图")
    parser.add_argument("--run", "--checkpoint", dest="run", type=Path, required=True,
                        help="训练运行目录（含 best.pth），也可直接给 best.pth 路径")
    parser.add_argument("--image", type=Path, nargs="+", required=True,
                        help="待解释图片路径（可多张；只用 train/val，严禁用 test）")
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("outputs/figures"),
                        help="图片输出目录")
    parser.add_argument("--model", dest="model_name", default=None,
                        help="模型名（用于输出文件名），默认取权重里的 config.model")
    parser.add_argument("--class-idx", type=int, default=None,
                        help="目标类别 0–4，默认取预测置信度最高的类别")
    parser.add_argument("--device", default=None, help="cpu / cuda，默认自动选择")
    parser.add_argument("--dpi", type=int, default=DPI)
    args = parser.parse_args(argv)
    run = Path(args.run)
    checkpoint = run if run.is_file() else run / "best.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"找不到权重文件: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state.get("config", {})
    model_name = args.model_name or config.get("model") or checkpoint.parent.name
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, labels = load_model(checkpoint, device)
    layer = find_target_layer(model)
    paths = []
    for image_path in args.image:
        original, overlay, info = gradcam_overlay(image_path, model, labels, layer, args.class_idx)
        out_path = Path(args.out) / f"{model_name}_{image_path.stem}_gradcam.png"
        plot_gradcam(original, overlay, out_path, title=f"{model_name} / {image_path.name}",
                     info=info, dpi=args.dpi)
        print(f"{out_path} | 预测: {info['pred_label']} ({info['pred_conf']:.1%})")
        paths.append(out_path)
    return paths


if __name__ == "__main__":
    main()