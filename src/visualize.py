"""读取训练日志、评估汇总、测速表和逐图预测表，输出曲线图、多模型对比图和预测样例图。"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

from .config import CLASS_CN, CLASS_TO_IDX, LOG_FIELDS, PRED_FIELDS

DPI = 300
CJK_FONTS = ("Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei")
SUMMARY_FIELDS = ("model", "data", "split", "n_samples", "accuracy",
                  "precision_macro", "recall_macro", "f1_macro")
BENCHMARK_REQUIRED = ("model", "device", "params_m", "weight_mb", "latency_ms")
LABELS = tuple(sorted(CLASS_TO_IDX, key=CLASS_TO_IDX.get))


def setup_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def read_history(path):
    path = Path(path)
    if path.is_dir():
        path = path / "history.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = [name for name in LOG_FIELDS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"history.csv 缺少字段: {missing}")
        rows = [{name: float(row[name]) for name in LOG_FIELDS} for row in reader]
    if not rows:
        raise ValueError(f"history.csv 没有数据行: {path}")
    if any(not math.isfinite(value) for row in rows for value in row.values()):
        raise ValueError("history.csv 含非有限值")
    return rows


def _read_config(run_dir):
    run_dir = Path(run_dir)
    candidates = [run_dir / "best.pth", run_dir / "last.pth"] if run_dir.is_dir() else [run_dir]
    for path in candidates:
        if path.exists():
            import torch

            state = torch.load(path, map_location="cpu", weights_only=True)
            return state.get("config", {})
    return {}


def plot_history(history, out_dir, stem, dpi=DPI, mock=False, model=None, data_name=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()
    t = {
        "epoch": "Epoch 训练轮次" if cjk else "Epoch",
        "loss": "Loss 损失" if cjk else "Loss",
        "acc": "Accuracy 准确率" if cjk else "Accuracy",
        "train": "训练集 train" if cjk else "train",
        "val": "验证集 val" if cjk else "val",
        "loss_title": "训练与验证 Loss 曲线" if cjk else "Train / Val Loss",
        "acc_title": "训练与验证 Accuracy 曲线" if cjk else "Train / Val Accuracy",
        "best": "最优验证" if cjk else "best val",
        "mock": "模拟数据，仅测试，不用于报告" if cjk else "MOCK DATA - TEST ONLY",
    }
    epochs = [int(r["epoch"]) for r in history]
    tag = " / ".join(name for name in (model, data_name) if name)
    paths = []
    for kind, title in (("loss", t["loss_title"]), ("acc", t["acc_title"])):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        tr, va = f"train_{kind}", f"val_{kind}"
        ax.plot(epochs, [r[tr] for r in history], "-o", color="#1f77b4", lw=1.6, ms=4, label=t["train"])
        ax.plot(epochs, [r[va] for r in history], "--s", color="#d62728", lw=1.6, ms=4, label=t["val"])
        pick = min if kind == "loss" else max
        best = pick(history, key=lambda r: r[va])
        best_x = int(best["epoch"])
        values = [r[tr] for r in history] + [r[va] for r in history]
        low, high = min(values), max(values)
        relative = (best[va] - low) / (high - low) if high > low else 0.5
        # 靠近右边界时把标注放到点的左侧，避免文字超出边框；点偏上时放到下方、偏下时放到上方，
        # 再加半透明白底避免压住曲线
        near_right = best_x > epochs[0] + 0.6 * (epochs[-1] - epochs[0]) if len(epochs) > 1 else False
        dx = -8 if near_right else 8
        dy = -36 if relative > 0.55 else 22
        ax.annotate(f"{t['best']} {best[va]:.3f}\nepoch {best_x}",
                    xy=(best_x, best[va]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, ha="right" if near_right else "left", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.5, alpha=0.88),
                    arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))
        ax.set_xlabel(t["epoch"])
        if len(epochs) <= 15:
            ax.set_xticks(epochs)
        ax.set_ylabel(t[kind])
        ax.set_title(f"{title}（{tag}）" if tag else title, fontsize=11 if tag else 12)
        ax.grid(alpha=0.3, ls="--")
        if kind == "acc":
            low = min(min(r[tr], r[va]) for r in history)
            ax.set_ylim(0, 1.12) if low >= 0 else None
        else:
            ax.margins(y=0.18)
        if len(epochs) > 1:
            span = epochs[-1] - epochs[0]
            ax.set_xlim(epochs[0] - 0.45 * span / max(len(epochs) - 1, 1),
                        epochs[-1] + 0.55 * span / max(len(epochs) - 1, 1))
        else:
            ax.set_xlim(epochs[0] - 0.8, epochs[0] + 0.8)
        ax.legend(frameon=False, loc="best")
        if mock:
            fig.text(0.5, 0.5, t["mock"], ha="center", va="center", fontsize=20, color="0.55",
                     alpha=0.35, rotation=18)
        fig.tight_layout()
        path = out_dir / f"{stem}_{kind}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def read_metrics(paths):
    """读取一个或多个 metrics_summary.csv，返回数值化后的行列表。"""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rows = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            path = path / "metrics_summary.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            missing = [name for name in SUMMARY_FIELDS if name not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"metrics_summary.csv 缺少字段: {missing}")
            for raw in reader:
                row = {"model": raw["model"], "data": raw["data"], "split": raw["split"],
                       "n_samples": int(raw["n_samples"])}
                for name in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
                    row[name] = float(raw[name])
                rows.append(row)
    if not rows:
        raise ValueError("metrics_summary.csv 没有数据行")
    return rows


def read_benchmark(path):
    """读取 benchmark_summary_*.csv（只需 model/device/params_m/weight_mb/latency_ms）。"""
    path = Path(path)
    if path.is_dir():
        candidates = sorted(path.glob("benchmark_summary_*.csv"))
        if not candidates:
            raise FileNotFoundError(f"目录下没有 benchmark_summary_*.csv: {path}")
        path = candidates[-1]
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = [name for name in BENCHMARK_REQUIRED if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"benchmark_summary 缺少字段: {missing}")
        rows = []
        for raw in reader:
            rows.append({"model": raw["model"], "device": raw.get("device", ""),
                         "params_m": float(raw["params_m"]), "weight_mb": float(raw["weight_mb"]),
                         "latency_ms": float(raw["latency_ms"])})
    if not rows:
        raise ValueError(f"benchmark_summary 没有数据行: {path}")
    return rows


def _tag_from_metrics(rows):
    data_names = sorted({row["data"] for row in rows})
    splits = sorted({row["split"] for row in rows})
    return f"{'/'.join(data_names)} / {'/'.join(splits)}"


def _boxes_overlap(first, second, pad=0.0):
    return not (first.x1 + pad <= second.x0 or second.x1 + pad <= first.x0 or
                first.y1 + pad <= second.y0 or second.y1 + pad <= first.y0)


def place_point_labels(ax, points, texts, fontsize=8):
    """给散点图添加不重叠、不越界的标签；返回 annotation 列表。"""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    pad = 3.0
    offsets = [(8, 7), (-8, 7), (8, -13), (-8, -13), (8, 20), (-8, 20),
               (8, -26), (-8, -26), (0, 16), (0, -22), (18, 0), (-18, 0)]
    placed = []
    annotations = []
    for (x, y), text in zip(points, texts):
        chosen = None
        for dx, dy in offsets:
            align = "left" if dx > 0 else ("right" if dx < 0 else "center")
            annotation = ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                                     fontsize=fontsize, ha=align, va="center", zorder=5)
            box = annotation.get_window_extent(renderer)
            inside = (box.x0 >= axes_box.x0 + pad and box.x1 <= axes_box.x1 - pad and
                      box.y0 >= axes_box.y0 + pad and box.y1 <= axes_box.y1 - pad)
            if inside and not any(_boxes_overlap(box, other, pad) for other in placed):
                chosen = annotation
                break
            annotation.remove()
        if chosen is None:
            chosen = ax.annotate(text, xy=(x, y), xytext=(8, 7), textcoords="offset points",
                                 fontsize=fontsize, ha="left", va="center", zorder=5)
        placed.append(chosen.get_window_extent(renderer))
        annotations.append(chosen)
    return annotations


def plot_model_comparison(rows, out_dir, stem, benchmark_rows=None, dpi=DPI, ablation=False):
    """绘制多模型 Accuracy / Macro-F1 柱状图；有测速表时追加精度-耗时/体积权衡图。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()
    t = {
        "acc": "Accuracy 准确率" if cjk else "Accuracy",
        "f1": "Macro-F1" if cjk else "Macro-F1",
        "score": "分数" if cjk else "Score",
        "title": ("消融实验对比" if cjk else "Ablation Study") if ablation
                 else ("模型指标对比" if cjk else "Model Comparison"),
        "latency": "单张推理耗时 (ms)" if cjk else "Latency (ms)",
        "weight": "权重文件体积 (MB)" if cjk else "Weight size (MB)",
        "acc_y": "Accuracy 准确率" if cjk else "Accuracy",
        "trade_title": "精度-效率权衡" if cjk else "Accuracy vs Efficiency",
    }
    tag = _tag_from_metrics(rows)
    same_data = len({row["data"] for row in rows}) == 1 and len({row["split"] for row in rows}) == 1
    labels = [row["model"] if same_data else f"{row['model']}\n{row['data']}/{row['split']}" for row in rows]
    if ablation:
        names = {
            "resnet18": "ResNet-18\n预训练+增强（基线）" if cjk else "ResNet-18\npretrained+aug (base)",
            "resnet18_scratch": "ResNet-18\n从头训练（无预训练）" if cjk else "ResNet-18\nfrom scratch",
            "resnet18_noaug": "ResNet-18\n关闭数据增强" if cjk else "ResNet-18\nno augmentation",
        }
        labels = [names.get(row["model"], row["model"]) for row in rows]
    paths = []
    fig, ax = plt.subplots(figsize=(max(6.6, 1.6 * len(rows) + 2.2), 4.7))
    x = np.arange(len(rows))
    width = 0.36
    bars_acc = ax.bar(x - width / 2, [row["accuracy"] for row in rows], width, label=t["acc"], color="#1f77b4")
    bars_f1 = ax.bar(x + width / 2, [row["f1_macro"] for row in rows], width, label=t["f1"], color="#ff7f0e")
    for bars in (bars_acc, bars_f1):
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel(t["score"])
    ax.set_title(f"{t['title']}（{tag}）" if cjk else f"{t['title']} ({tag})", fontsize=12, pad=30)
    ax.grid(axis="y", alpha=0.3, ls="--")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    compare_path = out_dir / f"{stem}_accuracy_f1.png"
    fig.savefig(compare_path, dpi=dpi)
    plt.close(fig)
    paths.append(compare_path)

    if benchmark_rows and not ablation:
        bench = {row["model"]: row for row in benchmark_rows}
        joined = [(row, bench[row["model"]]) for row in rows if row["model"] in bench]
        if joined:
            fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5))
            for ax, key, xlabel in ((axes[0], "latency_ms", t["latency"]), (axes[1], "weight_mb", t["weight"])):
                xs = [item[key] for _, item in joined]
                ys = [row["accuracy"] for row, _ in joined]
                ax.scatter(xs, ys, s=65, color="#2ca02c", zorder=3)
                x_span = max(xs) - min(xs)
                if x_span <= 0:
                    x_span = max(abs(xs[0]), 1.0) * 0.4
                y_span = max(max(ys) - min(ys), 0.05)
                ax.set_xlim(min(xs) - 0.10 * x_span, max(xs) + 0.30 * x_span)
                ax.set_ylim(max(0.0, min(ys) - 0.30 * y_span), min(1.04, max(ys) + 0.35 * y_span))
                place_point_labels(ax, list(zip(xs, ys)), [row["model"] for row, _ in joined])
                ax.set_xlabel(xlabel)
                ax.set_ylabel(t["acc_y"])
                ax.grid(alpha=0.3, ls="--")
            title = f"{t['trade_title']}（{tag}）" if cjk else f"{t['trade_title']} ({tag})"
            fig.suptitle(title, fontsize=12)
            fig.tight_layout()
            trade_path = out_dir / f"{stem}_tradeoff.png"
            fig.savefig(trade_path, dpi=dpi)
            plt.close(fig)
            paths.append(trade_path)
    return paths


def read_predictions(path):
    """读取 evaluate 生成的逐图预测表，返回数值化后的行列表（保持文件顺序）。"""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = [name for name in PRED_FIELDS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"预测表缺少字段: {missing}")
        rows = []
        for raw in reader:
            rows.append({
                "filepath": raw["filepath"],
                "true_label": raw["true_label"],
                "pred_label": raw["pred_label"],
                "confidence": float(raw["confidence"]),
            })
    if not rows:
        raise ValueError(f"预测表没有数据行: {path}")
    return rows


def pick_prediction_samples(rows, correct_per_class=1, wrong_max=4):
    """每类取置信度最高的一张正确样例；错分样例按置信度从高到低取前 wrong_max 张。"""
    correct = []
    for name in LABELS:
        candidates = [row for row in rows if row["true_label"] == name and row["pred_label"] == name]
        candidates.sort(key=lambda row: row["confidence"], reverse=True)
        correct.extend(candidates[:max(0, correct_per_class)])
    wrong = [row for row in rows if row["true_label"] != row["pred_label"]]
    wrong.sort(key=lambda row: row["confidence"], reverse=True)
    return correct, wrong[:max(0, wrong_max)]


def _plot_prediction_grid(items, data_root, path, title, empty_text, dpi=DPI):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()
    data_root = Path(data_root)
    cols = min(5, len(items)) if items else 1
    rows = math.ceil(len(items) / cols) if items else 1
    display_width = sum(2 if ord(char) > 127 else 1 for char in title)
    fig_width = max(2.6 * cols, max(3.2, 0.10 * display_width + 1.0))
    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, 3.15 * rows + 0.8), squeeze=False)
    flat = [axes[i][j] for i in range(rows) for j in range(cols)]
    if not items:
        flat[0].axis("off")
        flat[0].text(0.5, 0.5, empty_text, ha="center", va="center", fontsize=13, color="0.4")
    for ax, item in zip(flat, items):
        image_path = data_root / item["filepath"]
        if not image_path.exists():
            raise FileNotFoundError(f"找不到预测图片: {image_path}")
        with Image.open(image_path) as image:
            ax.imshow(np.asarray(image.convert("RGB")))
        true_name, pred_name = item["true_label"], item["pred_label"]
        if cjk:
            caption = (f"真实: {CLASS_CN[true_name]} ({true_name})\n"
                       f"预测: {CLASS_CN[pred_name]} ({pred_name})\n"
                       f"置信度: {item['confidence']:.1%}")
        else:
            caption = f"True: {true_name}\nPred: {pred_name}\nConf: {item['confidence']:.1%}"
        ax.set_title(caption, fontsize=8)
        ax.axis("off")
    for ax in flat[len(items):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_prediction_samples(rows, data_root, out_dir, stem, dpi=DPI, correct_per_class=1, wrong_max=4):
    """输出典型正确样例图与典型错分样例图（各一张，300 DPI）。"""
    out_dir = Path(out_dir)
    correct, wrong = pick_prediction_samples(rows, correct_per_class, wrong_max)
    cjk = setup_font()
    correct_title = f"典型预测正确样例（{stem}）" if cjk else f"Correct Samples ({stem})"
    wrong_title = f"典型错分样例（{stem}）" if cjk else f"Misclassified Samples ({stem})"
    empty_correct = "没有正确样本" if cjk else "No correct samples"
    empty_wrong = "本划分没有错分样本" if cjk else "No misclassified samples"
    paths = [
        _plot_prediction_grid(correct, data_root, out_dir / f"{stem}_correct_samples.png",
                              correct_title, empty_correct, dpi),
        _plot_prediction_grid(wrong, data_root, out_dir / f"{stem}_wrong_samples.png",
                              wrong_title, empty_wrong, dpi),
    ]
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description="绘制训练曲线、多模型对比图或预测样例图")
    parser.add_argument("--run", "--history", dest="run", type=Path, default=None,
                        help="训练运行目录（含 history.csv），也可直接给 csv 路径")
    parser.add_argument("--summary", type=Path, nargs="+", default=None,
                        help="一个或多个 metrics_summary.csv，用于多模型对比图")
    parser.add_argument("--benchmark", type=Path, default=None,
                        help="可选 benchmark_summary_*.csv，用于精度-耗时/体积权衡图")
    parser.add_argument("--predictions", type=Path, default=None,
                        help="evaluate 生成的 *_predictions.csv，用于正确/错分样例图")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="数据集根目录（含 val/），配合 --predictions 定位图片")
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("outputs/figures"),
                        help="图片输出目录")
    parser.add_argument("--model", help="模型名，默认读取权重里的 config.model")
    parser.add_argument("--data", dest="data_name", help="数据划分名，默认取 config.data 的目录名")
    parser.add_argument("--mock", action="store_true", help="标注为模拟数据，不用于报告")
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument("--stem", default=None, help="输出文件名前缀，默认按输入自动生成")
    parser.add_argument("--ablation", action="store_true",
                        help="按消融实验对比图样式输出（resnet18 基线 / scratch / noaug）")
    parser.add_argument("--correct-per-class", type=int, default=1, help="每类正确样例张数，默认 1")
    parser.add_argument("--wrong-max", type=int, default=4, help="错分样例最多展示张数，默认 4")
    args = parser.parse_args(argv)

    if args.summary:
        rows = read_metrics(args.summary)
        bench = read_benchmark(args.benchmark) if args.benchmark else None
        data_names = {row["data"] for row in rows}
        splits = {row["split"] for row in rows}
        data_part = next(iter(data_names)) if len(data_names) == 1 else "multi"
        split_part = next(iter(splits)) if len(splits) == 1 else "mixed"
        prefix = "ablation" if args.ablation else "compare"
        stem = args.stem or f"{prefix}_{data_part}_{split_part}"
        paths = plot_model_comparison(rows, args.out, stem, bench, args.dpi, args.ablation)
        for path in paths:
            print(path)
        return paths

    if args.predictions:
        if args.data_root is None:
            parser.error("--predictions 需要同时提供 --data-root")
        rows = read_predictions(args.predictions)
        stem = args.stem or args.predictions.stem.removesuffix("_predictions")
        paths = plot_prediction_samples(rows, args.data_root, args.out, stem, args.dpi,
                                        args.correct_per_class, args.wrong_max)
        for path in paths:
            print(path)
        return paths

    if args.run:
        history = read_history(args.run)
        config = {} if args.model and args.data_name else _read_config(args.run)
        model = args.model or config.get("model") or args.run.name
        data_name = args.data_name or Path(str(config.get("data", ""))).name or "data"
        paths = plot_history(history, args.out, f"{model}_{data_name}", args.dpi, args.mock, model, data_name)
        for path in paths:
            print(path)
        return paths

    parser.error("请提供 --run/--history、--summary 或 --predictions 之一")


if __name__ == "__main__":
    main()