"""加载 best.pth 计算 Accuracy、宏平均 Precision / Recall / F1、各类别指标与 5×5 混淆矩阵。

默认评估 val；test 仅在模型定版后由负责人执行唯一一次最终评估（不用于调参或选模）。
输出 metrics_summary.csv、逐图预测表、各类别指标与固定类别顺序的混淆矩阵图。
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .config import CLASS_CN, CLASS_TO_IDX, PRED_FIELDS
from .dataset import make_loader
from .predict import load_model
from .visualize import DPI, setup_font

# 固定类别顺序 0–4：按 CLASS_TO_IDX 的索引排序，与 ImageFolder / checkpoints 保持一致
LABELS = tuple(sorted(CLASS_TO_IDX, key=CLASS_TO_IDX.get))
SUMMARY_FIELDS = ("model", "data", "split", "n_samples", "accuracy",
                  "precision_macro", "recall_macro", "f1_macro")
PER_CLASS_FIELDS = ("label", "precision", "recall", "f1", "support")


def _to_indices(values, labels):
    index = {name: i for i, name in enumerate(labels)}
    result = []
    for value in values:
        if isinstance(value, str):
            if value not in index:
                raise ValueError(f"未知类别标签: {value}")
            result.append(index[value])
        else:
            value = int(value)
            if not 0 <= value < len(labels):
                raise ValueError(f"类别索引越界: {value}")
            result.append(value)
    return result


def compute_metrics(true_labels, pred_labels, labels=LABELS):
    """计算 Accuracy、宏平均 Precision/Recall/F1、各类别指标与固定顺序混淆矩阵。"""
    labels = tuple(labels)
    if len(true_labels) != len(pred_labels):
        raise ValueError("真实标签与预测标签数量不一致")
    if not true_labels:
        raise ValueError("没有可评估的样本")
    y_true = _to_indices(true_labels, labels)
    y_pred = _to_indices(pred_labels, labels)
    ids = list(range(len(labels)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average=None, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=ids)
    per_class = [
        {"label": name, "precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(f1[i]), "support": int(support[i])}
        for i, name in enumerate(labels)
    ]
    return {
        "n_samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(sum(precision) / len(labels)),
        "recall_macro": float(sum(recall) / len(labels)),
        "f1_macro": float(sum(f1) / len(labels)),
        "confusion_matrix": matrix,
        "per_class": per_class,
    }


@torch.inference_mode()
def collect_predictions(model, labels, loader, data_root):
    """按 loader.dataset.samples 顺序输出逐图预测，confidence 取最高 softmax 概率。"""
    labels = tuple(labels)
    dataset = loader.dataset
    if tuple(dataset.classes) != labels:
        raise ValueError(f"数据类别顺序与模型不一致: {dataset.classes} != {list(labels)}")
    samples = [Path(sample[0]) for sample in dataset.samples]
    root = Path(data_root).resolve()
    device = next(model.parameters()).device
    model.eval()
    rows = []
    offset = 0
    for images, targets in loader:
        probs = model(images.to(device)).softmax(dim=1)
        confidence, predicted = probs.max(dim=1)
        for i in range(len(targets)):
            path = samples[offset + i].resolve()
            try:
                filepath = path.relative_to(root).as_posix()
            except ValueError:
                filepath = path.as_posix()
            rows.append({
                "filepath": filepath,
                "true_label": labels[int(targets[i])],
                "pred_label": labels[int(predicted[i])],
                "confidence": float(confidence[i]),
            })
        offset += len(targets)
    if offset != len(samples):
        raise RuntimeError(f"预测数量与数据集不一致: {offset} != {len(samples)}")
    return rows


def plot_confusion(matrix, path, model=None, data_name=None, split="val", labels=LABELS, dpi=DPI):
    """绘制固定类别顺序的混淆矩阵热图（格内为样本数与行占比），300 DPI。"""
    labels = tuple(labels)
    matrix = np.asarray(matrix, dtype=float)
    expected = (len(labels), len(labels))
    if matrix.shape != expected:
        raise ValueError(f"混淆矩阵尺寸应为 {expected}，实际为 {matrix.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()
    t = {
        "title": "混淆矩阵" if cjk else "Confusion Matrix",
        "pred": "预测类别" if cjk else "Predicted label",
        "true": "真实类别" if cjk else "True label",
        "count": "样本数" if cjk else "Count",
    }
    tag = " / ".join(name for name in (model, data_name, split) if name)
    title = f"{t['title']}（{tag}）" if (tag and cjk) else (f"{t['title']} ({tag})" if tag else t["title"])
    ticks = [f"{CLASS_CN[name]}\n{name}" if cjk else name for name in labels]
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    image = ax.imshow(matrix, cmap="Blues")
    row_sums = matrix.sum(axis=1, keepdims=True)
    vmax = float(matrix.max()) if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix[i, j])
            share = value / row_sums[i, 0] if row_sums[i, 0] else 0.0
            ax.text(j, i, f"{value}\n{share:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if value > vmax * 0.6 else "black")
    ax.set_xticks(range(len(labels)), ticks, fontsize=8, rotation=0 if cjk else 20)
    ax.set_yticks(range(len(labels)), ticks, fontsize=8)
    ax.set_xlabel(t["pred"])
    ax.set_ylabel(t["true"])
    ax.set_title(title, fontsize=12)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(t["count"])
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    return path


def save_predictions(rows, path):
    formatted = [{
        "filepath": row["filepath"],
        "true_label": row["true_label"],
        "pred_label": row["pred_label"],
        "confidence": f"{float(row['confidence']):.6f}",
    } for row in rows]
    return _write_csv(path, PRED_FIELDS, formatted)


def save_per_class(per_class, path):
    formatted = [{
        "label": item["label"],
        "precision": f"{item['precision']:.6f}",
        "recall": f"{item['recall']:.6f}",
        "f1": f"{item['f1']:.6f}",
        "support": item["support"],
    } for item in per_class]
    return _write_csv(path, PER_CLASS_FIELDS, formatted)


def save_summary(summary, path):
    """写入/更新 outputs/metrics_summary.csv，同一 model+data+split 只保留最新一行。"""
    path = Path(path)
    row = {
        "model": summary["model"],
        "data": summary["data"],
        "split": summary["split"],
        "n_samples": summary["n_samples"],
        "accuracy": f"{summary['accuracy']:.6f}",
        "precision_macro": f"{summary['precision_macro']:.6f}",
        "recall_macro": f"{summary['recall_macro']:.6f}",
        "f1_macro": f"{summary['f1_macro']:.6f}",
    }
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames == list(SUMMARY_FIELDS):
                existing = list(reader)
    key = (row["model"], row["data"], row["split"])
    existing = [r for r in existing
                if (r.get("model"), r.get("data"), r.get("split")) != key]
    existing.append(row)
    existing.sort(key=lambda r: (r["data"], r["split"], r["model"]))
    return _write_csv(path, SUMMARY_FIELDS, existing)


def evaluate(run, data=None, split="val", out="outputs", model_name=None, data_name=None,
             batch_size=32, workers=0, device=None, dpi=DPI):
    """评估单次训练目录中的 best.pth；默认在 val 上评估，输出汇总、预测表和混淆矩阵。"""
    if split not in ("val", "test"):
        raise ValueError("split 只能是 val 或 test（测试集仅在模型定版后由负责人统一评估）")
    run = Path(run)
    checkpoint = run if run.is_file() else run / "best.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"找不到权重文件: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state.get("config", {})
    model_name = model_name or config.get("model") or checkpoint.parent.name
    if data is None:
        if not config.get("data"):
            raise ValueError("未指定 --data，且权重 config 中没有 data")
        data = config["data"]
    data_root = Path(data)
    if not (data_root / split).is_dir():
        raise FileNotFoundError(f"找不到数据划分目录: {data_root / split}")
    data_label = data_name or data_root.name
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net, labels = load_model(checkpoint, device)
    loader = make_loader(data_root, split, batch_size, workers, pin_memory=device.type == "cuda")
    rows = collect_predictions(net, labels, loader, data_root)
    metrics = compute_metrics([row["true_label"] for row in rows],
                              [row["pred_label"] for row in rows], labels)
    out = Path(out)
    stem = f"{model_name}_{data_label}_{split}"
    summary = {
        "model": model_name,
        "data": data_label,
        "split": split,
        "n_samples": metrics["n_samples"],
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
    }
    return {
        **summary,
        "confusion_matrix": metrics["confusion_matrix"],
        "per_class": metrics["per_class"],
        "rows": rows,
        "summary_path": save_summary(summary, out / "metrics_summary.csv"),
        "predictions_path": save_predictions(rows, out / "predictions" / f"{stem}_predictions.csv"),
        "per_class_path": save_per_class(metrics["per_class"], out / "predictions" / f"{stem}_per_class_metrics.csv"),
        "figure_path": plot_confusion(metrics["confusion_matrix"],
                                      out / "figures" / f"{stem}_confusion_matrix.png",
                                      model=model_name, data_name=data_label, split=split,
                                      labels=labels, dpi=dpi),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="加载 best.pth 计算分类指标并输出预测表与混淆矩阵（默认评估 val；test 仅在模型定版后由负责人统一评估一次）")
    parser.add_argument("--run", "--checkpoint", dest="run", type=Path, required=True,
                        help="训练运行目录（含 best.pth），也可直接给 best.pth 路径")
    parser.add_argument("--data", type=Path, default=None,
                        help="数据根目录（含 val/ 或 test/），默认取权重里的 config.data")
    parser.add_argument("--data-name", default=None,
                        help="数据划分名（用于输出文件名），默认取数据根目录名")
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="评估划分，默认 val；test 仅在模型定版后由负责人统一评估")
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("outputs"),
                        help="输出根目录（默认 outputs）")
    parser.add_argument("--model", dest="model_name", default=None,
                        help="模型名（用于输出文件名），默认取权重里的 config.model")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="cpu / cuda，默认自动选择")
    parser.add_argument("--dpi", type=int, default=DPI)
    args = parser.parse_args(argv)
    result = evaluate(args.run, args.data, args.split, args.out, args.model_name,
                      args.data_name, args.batch_size, args.workers, args.device, args.dpi)
    print(f"模型: {result['model']} | 数据: {result['data']} | 划分: {result['split']} | "
          f"样本数: {result['n_samples']}")
    print(f"Accuracy: {result['accuracy']:.4f} | Precision(macro): {result['precision_macro']:.4f} | "
          f"Recall(macro): {result['recall_macro']:.4f} | F1(macro): {result['f1_macro']:.4f}")
    for key in ("summary_path", "predictions_path", "per_class_path", "figure_path"):
        print(result[key])
    return result


if __name__ == "__main__":
    main()