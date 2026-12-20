"""测量已注册模型 best.pth 的参数量、权重体积和单张推理耗时，并合并写入 benchmark_summary_<设备>.csv。"""
import argparse
import csv
import re
import time
from pathlib import Path

import torch

from .config import IMAGE_SIZE
from .predict import load_model

BENCHMARK_FIELDS = ("model", "device", "n_params", "params_m", "weight_mb", "latency_ms",
                    "warmup", "repeats", "checkpoint")
CSV_REQUIRED = ("model", "device", "params_m", "weight_mb", "latency_ms")


def count_parameters(model):
    """总参数量（个）。"""
    return int(sum(parameter.numel() for parameter in model.parameters()))


def device_label(device):
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(device)
    return "CPU"


def device_slug(device):
    label = device_label(device)
    if torch.device(device).type != "cuda":
        return "cpu"
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", label).strip("_").lower()
    return f"cuda_{slug}" if slug else "cuda"


def measure_latency(model, device, warmup=5, repeats=30):
    """固定 batch_size=1、输入 [1,3,224,224]，先预热再计时；CUDA 计时前后同步。"""
    device = torch.device(device)
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup 必须 >= 0，repeats 必须 >= 1")
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / repeats


def save_benchmark(summary, path):
    """写入/更新 benchmark_summary_<设备>.csv；同一 model+device 只保留最新一行。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "model": summary["model"],
        "device": summary["device"],
        "n_params": str(summary["n_params"]),
        "params_m": f"{summary['params_m']:.4f}",
        "weight_mb": f"{summary['weight_mb']:.4f}",
        "latency_ms": f"{summary['latency_ms']:.4f}",
        "warmup": str(summary["warmup"]),
        "repeats": str(summary["repeats"]),
        "checkpoint": summary["checkpoint"],
    }
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames == list(BENCHMARK_FIELDS):
                existing = list(reader)
    key = (row["model"], row["device"])
    existing = [item for item in existing
                if (item.get("model"), item.get("device")) != key]
    existing.append(row)
    existing.sort(key=lambda item: (item["device"], item["model"]))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=BENCHMARK_FIELDS)
        writer.writeheader()
        writer.writerows(existing)
    temp.replace(path)
    return path


def benchmark(run, device=None, warmup=5, repeats=30, out="outputs", model_name=None):
    """测量单个训练目录 best.pth 的三项工程指标；不访问任何数据划分或测试集。"""
    run = Path(run)
    checkpoint = run if run.is_file() else run / "best.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"找不到权重文件: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state.get("config", {})
    model_name = model_name or config.get("model") or checkpoint.parent.name
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_model(checkpoint, device)
    model.eval()
    n_params = count_parameters(model)
    weight_mb = checkpoint.stat().st_size / (1024 * 1024)
    latency_ms = measure_latency(model, device, warmup, repeats)
    summary = {
        "model": model_name,
        "device": device_label(device),
        "n_params": n_params,
        "params_m": n_params / 1_000_000,
        "weight_mb": weight_mb,
        "latency_ms": latency_ms,
        "warmup": int(warmup),
        "repeats": int(repeats),
        "checkpoint": checkpoint.as_posix(),
    }
    path = save_benchmark(summary, Path(out) / f"benchmark_summary_{device_slug(device)}.csv")
    return {**summary, "csv_path": path}


def main(argv=None):
    parser = argparse.ArgumentParser(description="测量 best.pth 的参数量、权重体积与单张推理耗时")
    parser.add_argument("--run", "--checkpoint", dest="run", type=Path, required=True,
                        help="训练运行目录（含 best.pth），也可直接给 best.pth 路径")
    parser.add_argument("--model", dest="model_name", default=None,
                        help="模型名，默认取权重里的 config.model")
    parser.add_argument("--device", default=None, help="cpu / cuda，默认自动选择")
    parser.add_argument("--warmup", type=int, default=5, help="预热次数，默认 5")
    parser.add_argument("--repeats", type=int, default=30, help="正式计时次数，默认 30")
    parser.add_argument("--out", "--output", dest="out", type=Path, default=Path("outputs"),
                        help="输出根目录（默认 outputs）")
    args = parser.parse_args(argv)
    result = benchmark(args.run, args.device, args.warmup, args.repeats, args.out, args.model_name)
    print(f"模型: {result['model']} | 设备: {result['device']} | 参数量: {result['params_m']:.4f} M | "
          f"权重体积: {result['weight_mb']:.4f} MB | 单张推理耗时: {result['latency_ms']:.4f} ms "
          f"(batch=1, warmup={result['warmup']}, repeats={result['repeats']})")
    print(result["csv_path"])
    return result


if __name__ == "__main__":
    main()