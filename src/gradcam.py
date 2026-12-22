"""纯 PyTorch Hook 实现的 Grad-CAM：自动定位最后一层卷积，输出原图与热力图叠加对比。"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import transforms as T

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
    """读取图片并生成 Grad-CAM 叠加图。

    展示用原图与热力叠加底图统一做 Resize(256)+CenterCrop(224)，与模型实际视野 1:1 对齐。
    返回 (原图 RGB 浮点数组[224,224,3], 叠加图浮点数组[224,224,3], 信息字典)。
    """
    with Image.open(image_path) as raw:
        image = raw.convert("RGB")
    view = T.CenterCrop(IMAGE_SIZE)(T.Resize(256)(image))
    original = np.asarray(view, dtype=np.float32) / 255.0
    tensor = transform()(image)
    if target_layer is None:
        target_layer = find_target_layer(model)
    cam, target_idx, probs = compute_gradcam(model, tensor, target_layer, class_idx)
    cam_np = cam.numpy()
    heat = plt.get_cmap("jet")(cam_np)[..., :3]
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


def plot_gradcam_grid(results, path, tag=None, cols=5, dpi=DPI):
    """把多张 Grad-CAM 叠加图拼成汇总图（例如 5 类船型各 1–2 张）。"""
    if not results:
        raise ValueError("没有可拼接的 Grad-CAM 结果")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()
    cols = max(1, min(int(cols), len(results)))
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.95 * rows + 0.65), squeeze=False)
    flat = [axes[i][j] for i in range(rows) for j in range(cols)]
    for ax, (image_path, overlay, info) in zip(flat, results):
        ax.imshow(overlay)
        ax.axis("off")
        pred_name, target_name = info["pred_label"], info["target_label"]
        if cjk:
            caption = f"{Path(image_path).name}\n{CLASS_CN[pred_name]} {info['pred_conf']:.1%}"
            if target_name != pred_name:
                caption += f"\n目标: {CLASS_CN[target_name]}"
        else:
            caption = f"{Path(image_path).name}\n{pred_name} {info['pred_conf']:.1%}"
        ax.set_title(caption, fontsize=8)
    for ax in flat[len(results):]:
        ax.axis("off")
    if tag:
        title = f"Grad-CAM 汇总（{tag}）" if cjk else f"Grad-CAM summary ({tag})"
    else:
        title = "Grad-CAM 汇总" if cjk else "Grad-CAM summary"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="对 best.pth 和图片生成 Grad-CAM 原图/叠加对比图")
    parser.add_argument("--run", "--checkpoint", dest="run", type=Path, required=True,
                        help="训练运行目录（含 best.pth），也可直接给 best.pth 路径")
    parser.add_argument("--image", type=Path, nargs="+", required=True,
                        help="待解释图片路径（可多张）；开发调试仅用 train/val，终版定型后可对 test 代表图生成可解释性热力图（不参与调参或选模）")
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("outputs/figures"),
                        help="图片输出目录")
    parser.add_argument("--model", dest="model_name", default=None,
                        help="模型名（用于输出文件名），默认取权重里的 config.model")
    parser.add_argument("--class-idx", type=int, default=None,
                        help="目标类别 0–4，默认取预测置信度最高的类别")
    parser.add_argument("--device", default=None, help="cpu / cuda，默认自动选择")
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument("--grid", action="store_true",
                        help="把本批图片的 Grad-CAM 叠加图拼成一张汇总图")
    parser.add_argument("--grid-cols", type=int, default=5, help="汇总图列数，默认 5")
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
    results = []
    for image_path in args.image:
        original, overlay, info = gradcam_overlay(image_path, model, labels, layer, args.class_idx)
        out_path = Path(args.out) / f"{model_name}_{image_path.stem}_gradcam.png"
        plot_gradcam(original, overlay, out_path, title=f"{model_name} / {image_path.name}",
                     info=info, dpi=args.dpi)
        print(f"{out_path} | 预测: {info['pred_label']} ({info['pred_conf']:.1%})")
        paths.append(out_path)
        results.append((image_path, overlay, info))
    if args.grid:
        grid_path = Path(args.out) / f"{model_name}_gradcam_grid.png"
        plot_gradcam_grid(results, grid_path, tag=model_name, cols=args.grid_cols, dpi=args.dpi)
        print(grid_path)
        paths.append(grid_path)
    return paths


if __name__ == "__main__":
    main()