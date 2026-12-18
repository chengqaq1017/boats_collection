"""读取单次训练目录的 history.csv，输出训练/验证的 Loss 与 Accuracy 两张曲线图。"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from .config import LOG_FIELDS

DPI = 300
CJK_FONTS = ("Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei")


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
    for name in ("best.pth", "last.pth"):
        path = run_dir / name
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
        ax.annotate(f"{t['best']} {best[va]:.3f}\nepoch {int(best['epoch'])}",
                    xy=(int(best["epoch"]), best[va]), xytext=(6, 12 if kind == "loss" else -28),
                    textcoords="offset points", fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))
        ax.set_xlabel(t["epoch"])
        if len(epochs) <= 15:
            ax.set_xticks(epochs)
        ax.set_ylabel(t[kind])
        ax.set_title(f"{title}（{tag}）" if tag else title, fontsize=11 if tag else 12)
        ax.grid(alpha=0.3, ls="--")
        if kind == "acc":
            low = min(min(r[tr], r[va]) for r in history)
            ax.set_ylim(0, 1.05) if low >= 0 else None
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="根据 history.csv 绘制 Loss / Accuracy 曲线")
    parser.add_argument("--run", "--history", dest="run", type=Path, required=True,
                        help="训练运行目录（含 history.csv），也可直接给 csv 路径")
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("outputs/figures"),
                        help="图片输出目录")
    parser.add_argument("--model", help="模型名，默认读取权重里的 config.model")
    parser.add_argument("--data", dest="data_name", help="数据划分名，默认取 config.data 的目录名")
    parser.add_argument("--mock", action="store_true", help="标注为模拟数据，不用于报告")
    parser.add_argument("--dpi", type=int, default=DPI)
    args = parser.parse_args(argv)
    history = read_history(args.run)
    config = {} if args.model and args.data_name else _read_config(args.run)
    model = args.model or config.get("model") or args.run.name
    data_name = args.data_name or Path(str(config.get("data", ""))).name or "data"
    paths = plot_history(history, args.out, f"{model}_{data_name}", args.dpi, args.mock, model, data_name)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()