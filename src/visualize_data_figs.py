"""生成 Day 4–5 归档所需的 P5–P6 两张 300 DPI 图。

- 数据增强对比图：上排给出同一张原图在「无增强 / 有增强」两种预处理下的实际输出，
  下排左图为消融 B（ResNet-18 有/无数据增强）的验证集/测试集指标对比，
  下排右图为两者验证集准确率随 epoch 变化的曲线。
- 样本分布图：基于 data/full_v1/labels.csv 统计 5 类船型在 train/val/test 的样本分布，
  并给出划分总量与类别总量。

用法：
    .venv\\Scripts\\python.exe -m src.visualize_data_figs
    .venv\\Scripts\\python.exe -m src.visualize_data_figs --out outputs/figures --dpi 300
"""
import argparse
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .config import CLASS_CN, CLASS_TO_IDX, SEED
from .dataset import transform
from .visualize import DPI, read_history, setup_font

LABELS = tuple(sorted(CLASS_TO_IDX, key=CLASS_TO_IDX.get))  # 固定类别顺序（0–4）
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])
SPLIT_CN = {"train": "训练集 train", "val": "验证集 val", "test": "测试集 test"}
SPLIT_COLORS = {"train": "#1f77b4", "val": "#2ca02c", "test": "#d62728"}
AUG_MODEL = "resnet18"  # 消融 B 的基线（有增强）
AUG_ABL = "resnet18_noaug"  # 消融 B 的对照组（无增强）
DEFAULT_DATA_NAME = "full_v2"
DEFAULT_AUG_RUN = "v2_exp2_resnet18"
DEFAULT_NOAUG_RUN = "v2_ablationB_resnet18_noaug"


def _to_display(tensor):
    """把归一化后的张量还原成可显示的 HWC 图像。"""
    array = tensor.permute(1, 2, 0).numpy()
    return np.clip(array * IMAGENET_STD + IMAGENET_MEAN, 0.0, 1.0)


def read_metrics_csv(path):
    """读取 outputs/metrics_summary.csv 为 (model, split) -> dict。"""
    rows = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["model"], row["split"])
            rows[key] = {k: float(v) for k, v in row.items() if k not in ("model", "data", "split")}
    return rows


def read_label_counts(labels_csv):
    """按 labels.csv 统计 {split: {class_name: count}}。"""
    counts = {split: {name: 0 for name in LABELS} for split in ("train", "val", "test")}
    with Path(labels_csv).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            counts[row["split"]][row["class_name"]] += 1
    return counts


def plot_augmentation_compare(
    out_dir,
    data_root=Path("data"),
    history_root=Path("checkpoints"),
    dpi=DPI,
    data_name=DEFAULT_DATA_NAME,
    metrics_csv=None,
    aug_run=DEFAULT_AUG_RUN,
    noaug_run=DEFAULT_NOAUG_RUN,
):
    """绘制数据增强对比图：增强样例 + 消融 B 定量对比 + 验证集曲线。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()

    bulk_dir = Path(data_root) / data_name / "train" / "bulk_carrier"
    candidates = sorted(bulk_dir.glob("*.jpg"))
    if not candidates:
        raise FileNotFoundError(f"样例图片目录为空或不存在: {bulk_dir}")
    image_path = candidates[0]
    source = Image.open(image_path).convert("RGB")
    src_w, src_h = source.size

    # 同一张原图分别走「无增强」与「有增强」两条预处理流水线
    torch.manual_seed(SEED)
    random.seed(SEED)
    clean = transform(training=True, augment=False)(source)
    augmented = []
    for index in range(3):
        torch.manual_seed(SEED + index + 1)
        random.seed(SEED + index + 1)
        augmented.append(transform(training=True, augment=True)(source))

    fig = plt.figure(figsize=(13.6, 8.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.88, 1.15], hspace=0.34)
    # 原图保持真实宽高比，按宽高比分配列宽使 5 张图等高对齐且无拉伸变形
    top = outer[0].subgridspec(1, 5, width_ratios=[src_w / src_h, 1.0, 1.0, 1.0, 1.0], wspace=0.10)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.26)

    fig.text(
        0.5, 0.962,
        "数据增强对比（训练集流水线：随机裁剪 scale 0.8–1.0 + 水平翻转 + 旋转 ±15° + 颜色抖动 0.2）",
        ha="center", va="center", fontsize=12.8, fontweight="bold",
    )
    fig.text(
        0.5, 0.916,
        f"(a) 同一原图在无增强与随机增强流水线下的实际输出（样例：{image_path.name}）",
        ha="center", va="center", fontsize=10.2, color="0.25",
    )

    panels = [
        (f"原始图像\n（{src_w}×{src_h}）", np.asarray(source)),
        ("无增强基线\nResize(256)+CenterCrop(224)", _to_display(clean)),
    ]
    for index, tensor in enumerate(augmented, start=1):
        panels.append((f"有增强 · 随机样本 {index}\n（224×224）", _to_display(tensor)))
    for column, (title, picture) in enumerate(panels):
        ax = fig.add_subplot(top[0, column])
        ax.imshow(picture)
        ax.set_title(title, fontsize=8.8, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.72")
            spine.set_linewidth(0.8)

    # ---- 下排左：消融 B 定量对比（val / test 的 Acc 与 Macro-F1）----
    if metrics_csv is None:
        v2_csv = Path("outputs/v2_final/metrics_summary.csv")
        metrics_csv = v2_csv if (data_name == "full_v2" and v2_csv.exists()) else Path("outputs/metrics_summary.csv")
    metrics = read_metrics_csv(metrics_csv)
    spec = [("验证集 Acc", "val", "accuracy"), ("验证集 Macro-F1", "val", "f1_macro"),
            ("测试集 Acc", "test", "accuracy"), ("测试集 Macro-F1", "test", "f1_macro")]
    with_aug = [metrics[(AUG_MODEL, split)][field] * 100 for _, split, field in spec]
    without_aug = [metrics[(AUG_ABL, split)][field] * 100 for _, split, field in spec]

    ax = fig.add_subplot(bottom[0, 0])
    x = np.arange(len(spec))
    width = 0.36
    bars_a = ax.bar(x - width / 2, with_aug, width, label="有增强（ResNet-18）",
                    color="#1f77b4", edgecolor="white", linewidth=0.7)
    bars_b = ax.bar(x + width / 2, without_aug, width, label="无增强（ResNet-18 no-aug）",
                    color="#ff7f0e", edgecolor="white", linewidth=0.7)
    for bars in (bars_a, bars_b):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.75,
                    f"{bar.get_height():.2f}%", ha="center", va="bottom", fontsize=8.0)
    for index in range(len(spec)):
        delta = with_aug[index] - without_aug[index]
        if abs(delta) < 1e-6:
            mark = "Δ ±0.00 pp"
            color = "0.35"
        elif delta > 0:
            mark = f"Δ +{delta:.2f} pp"
            color = "#2ca02c"
        else:
            mark = f"Δ −{abs(delta):.2f} pp"
            color = "#d62728"
        ax.text(
            x[index], max(with_aug[index], without_aug[index]) + 3.6, mark,
            ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _, _ in spec], fontsize=9.2)
    ax.set_ylim(70, 105.5)
    ax.set_yticks(range(70, 105, 5))
    ax.set_ylabel("指标值（%）" if cjk else "Metric (%)", fontsize=9.5)
    ax.set_title(f"(b) 消融 B：有 / 无数据增强的指标对比（{data_name}）", fontsize=10.8, pad=10)
    ax.grid(axis="y", alpha=0.3, ls="--")
    ax.legend(frameon=False, fontsize=8.8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), handlelength=1.6, columnspacing=1.8)

    # ---- 下排右：验证集准确率曲线 ----
    ax = fig.add_subplot(bottom[0, 1])
    palette = {"有增强": "#1f77b4", "无增强": "#ff7f0e"}
    label_pos = {
        "有增强": (22.0, 97.6),
        "无增强": (22.0, 86.2),
    }
    for label, run in (("有增强", aug_run), ("无增强", noaug_run)):
        history = read_history(Path(history_root) / run)
        epochs = [int(row["epoch"]) for row in history]
        values = [row["val_acc"] * 100 for row in history]
        best = max(history, key=lambda row: row["val_acc"])
        best_x = int(best["epoch"])
        best_y = best["val_acc"] * 100
        ax.plot(epochs, values, lw=1.7, color=palette[label], label=f"{label}（最优 {best_y:.2f}%）")
        ax.scatter([best_x], [best_y], s=36, color=palette[label], edgecolor="white", linewidth=0.8, zorder=4)
        ax.annotate(
            f"{label}最优 {best_y:.2f}% (epoch {best_x})",
            xy=(best_x, best_y),
            xytext=label_pos[label],
            textcoords="data",
            fontsize=8.2,
            color=palette[label],
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=palette[label], lw=0.7, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=palette[label], lw=0.9, shrinkA=2, shrinkB=4),
            zorder=5,
        )
    ax.set_xlabel("Epoch 训练轮次" if cjk else "Epoch", fontsize=9.5)
    ax.set_ylabel("验证集 Accuracy（%）" if cjk else "Val Accuracy (%)", fontsize=9.5)
    ax.set_ylim(80.0, 99.5)
    ax.set_xlim(0, 41.5)
    ax.set_title("(c) 验证集准确率收敛曲线", fontsize=10.8, pad=10)
    ax.grid(alpha=0.3, ls="--")
    ax.legend(frameon=False, fontsize=8.6, loc="lower right")

    fig.subplots_adjust(left=0.055, right=0.985, top=0.855, bottom=0.115)
    path = out_dir / f"augmentation_compare_{data_name}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_sample_distribution(out_dir, data_root=Path("data"), dpi=DPI, data_name=DEFAULT_DATA_NAME):
    """绘制样本分布图：每类 train/val/test 堆叠柱 + 划分占比与类别总量。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cjk = setup_font()

    counts = read_label_counts(Path(data_root) / data_name / "labels.csv")
    totals = {split: sum(counts[split].values()) for split in counts}
    grand = sum(totals.values())
    stats_rows = {}
    stats_path = Path(data_root) / data_name / "stats.csv"
    if stats_path.exists():
        with stats_path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                stats_rows[row["class_name"]] = row

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 5.8),
        gridspec_kw={"width_ratios": [1.68, 1.0], "wspace": 0.25},
    )

    fig.text(
        0.5, 0.952,
        f"船舶分类数据集（data/{data_name}）样本分布与划分统计（总计 {grand} 张）",
        ha="center", va="center", fontsize=12.6, fontweight="bold",
    )

    # ---- 左：5 类 × 3 划分堆叠柱 ----
    x = np.arange(len(LABELS))
    bottom = np.zeros(len(LABELS))
    legend_handles = []
    for split in ("train", "val", "test"):
        values = np.array([counts[split][name] for name in LABELS], dtype=float)
        bars = ax.bar(x, values, 0.56, bottom=bottom, color=SPLIT_COLORS[split],
                      edgecolor="white", linewidth=0.8, label=SPLIT_CN[split])
        legend_handles.append(bars)
        for index, bar in enumerate(bars):
            if values[index] >= 18:  # 太窄的分段不挤文字
                ax.text(bar.get_x() + bar.get_width() / 2, bottom[index] + values[index] / 2,
                        f"{int(values[index])}", ha="center", va="center",
                        fontsize=8.2, color="white", fontweight="bold")
        bottom += values
    for index, name in enumerate(LABELS):
        total = int(sum(counts[split][name] for split in counts))
        ax.text(x[index], total + 3.2, f"{total} 张", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{CLASS_CN[name]}\n({name})" for name in LABELS], fontsize=8.8)
    ax.set_ylim(0, max(int(sum(counts[s][n] for s in counts)) for n in LABELS) + 22)
    ax.set_yticks(range(0, 201, 25))
    ax.set_ylabel("样本数（张）" if cjk else "Images", fontsize=9.5)
    ax.set_title("(a) 五类船型在各划分中的样本分布", fontsize=10.8, pad=10)
    ax.grid(axis="y", alpha=0.3, ls="--")

    # 顶部共享图例，确保左右子图标题严格水平对齐
    fig.legend(
        handles=legend_handles,
        labels=[SPLIT_CN[s] for s in ("train", "val", "test")],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=3,
        frameon=False,
        fontsize=9.2,
        columnspacing=2.2,
    )

    near_kept = [f"{CLASS_CN[name]} {stats_rows[name]['near_image']} 张"
                 for name in LABELS if name in stats_rows and int(stats_rows[name].get("near_image", 0)) > 0]
    note = f"数据来源：data/{data_name}/labels.csv（0 损坏 / 0 精确重复）；pHash/镜像近似组整组归入同一划分防泄漏：" + \
        ("、".join(near_kept) if near_kept else "无")
    fig.text(0.5, 0.042, note, ha="center", va="center", fontsize=8.5, color="0.35")

    # ---- 右：划分总量占比（水平条形，带数量与百分比）----
    splits = ["train", "val", "test"]
    totals_list = [totals[split] for split in splits]
    y = np.arange(len(splits))
    bars = ax2.barh(y, totals_list, 0.48, color=[SPLIT_COLORS[split] for split in splits],
                    edgecolor="white", linewidth=0.8)
    for bar, split, value in zip(bars, splits, totals_list):
        ax2.text(bar.get_width() + grand * 0.015, bar.get_y() + bar.get_height() / 2,
                 f"{value} 张（{value / grand * 100:.1f}%）", va="center", fontsize=9.0, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([SPLIT_CN[split] for split in splits], fontsize=9.2)
    ax2.set_xlim(0, max(totals_list) * 1.42)
    ax2.set_xticks(range(0, 801, 200))
    ax2.set_xlabel("样本数（张）" if cjk else "Images", fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_title("(b) 数据划分比例（7 : 1.5 : 1.5）", fontsize=10.8, pad=10)
    ax2.grid(axis="x", alpha=0.3, ls="--")

    fig.subplots_adjust(left=0.065, right=0.985, top=0.79, bottom=0.175)
    path = out_dir / f"sample_distribution_{data_name}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="生成 P5–P6 数据增强对比图与样本分布图（300 DPI）")
    parser.add_argument("--out", default="outputs/v2_final/figures", help="输出目录，默认 outputs/v2_final/figures")
    parser.add_argument("--data-name", default=DEFAULT_DATA_NAME, help="数据集目录名，默认 full_v2")
    parser.add_argument("--metrics", default=None, help="metrics_summary.csv 路径（默认按 data-name 自动定位）")
    parser.add_argument("--aug-run", default=DEFAULT_AUG_RUN, help="有增强基线 run 名，默认 v2_exp2_resnet18")
    parser.add_argument("--noaug-run", default=DEFAULT_NOAUG_RUN, help="无增强消融 run 名，默认 v2_ablationB_resnet18_noaug")
    parser.add_argument("--dpi", type=int, default=DPI, help="输出分辨率，默认 300")
    parser.add_argument("--only", choices=("aug", "dist"), default=None, help="只生成其中一张")
    args = parser.parse_args(argv)

    paths = []
    if args.only in (None, "aug"):
        paths.append(plot_augmentation_compare(
            args.out, dpi=args.dpi, data_name=args.data_name,
            metrics_csv=args.metrics, aug_run=args.aug_run, noaug_run=args.noaug_run,
        ))
    if args.only in (None, "dist"):
        paths.append(plot_sample_distribution(args.out, dpi=args.dpi, data_name=args.data_name))
    for path in paths:
        print(f"已生成: {path}")
    return paths


if __name__ == "__main__":
    main()
