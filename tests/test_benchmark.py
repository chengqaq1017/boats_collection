import csv
import tempfile
import unittest
from pathlib import Path

import torch

from src.benchmark import (BENCHMARK_FIELDS, benchmark, count_parameters, device_slug,
                           measure_latency)
from src.config import CLASS_TO_IDX
from src.models import build_model


def save_checkpoint(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    model = build_model("custom_cnn", pretrained=False)
    torch.save({
        "config": {"model": "custom_cnn", "data": "mock"},
        "class_to_idx": CLASS_TO_IDX,
        "epoch": 1,
        "model": model.state_dict(),
        "val_acc": 0.0,
    }, path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


class BenchmarkTest(unittest.TestCase):
    def test_benchmark_cpu_metrics_and_csv_merge(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            checkpoint = run / "best.pth"
            save_checkpoint(checkpoint)
            out = root / "outputs"
            result = benchmark(run, device="cpu", warmup=1, repeats=2, out=out)
            self.assertEqual(device_slug("cpu"), "cpu")
            self.assertEqual(result["model"], "custom_cnn")
            self.assertEqual(result["device"], "CPU")
            self.assertGreater(result["n_params"], 0)
            self.assertGreater(result["params_m"], 0)
            self.assertGreater(result["weight_mb"], 0)
            self.assertGreater(result["latency_ms"], 0)
            self.assertAlmostEqual(result["params_m"], result["n_params"] / 1_000_000, places=6)
            self.assertAlmostEqual(result["weight_mb"], checkpoint.stat().st_size / (1024 * 1024), places=4)
            csv_path = out / "benchmark_summary_cpu.csv"
            self.assertEqual(result["csv_path"], csv_path)
            fields, rows = read_csv(csv_path)
            self.assertEqual(tuple(fields), BENCHMARK_FIELDS)
            self.assertEqual(len(rows), 1)
            for name in ("model", "device", "n_params", "params_m", "weight_mb", "latency_ms"):
                self.assertIn(name, fields)
            self.assertEqual(rows[0]["model"], "custom_cnn")
            self.assertEqual(rows[0]["warmup"], "1")
            self.assertEqual(rows[0]["repeats"], "2")
            # 同名 model 重跑只更新，不新增重复行
            benchmark(run, device="cpu", warmup=1, repeats=2, out=out)
            _, rows = read_csv(csv_path)
            self.assertEqual(len(rows), 1)
            # 另一个模型名合并到同一张表
            benchmark(run, device="cpu", warmup=1, repeats=2, out=out, model_name="other_cnn")
            _, rows = read_csv(csv_path)
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["model"] for row in rows], ["custom_cnn", "other_cnn"])

    def test_helpers_and_missing_checkpoint(self):
        model = build_model("custom_cnn", pretrained=False).eval()
        self.assertEqual(count_parameters(model), sum(p.numel() for p in model.parameters()))
        self.assertGreater(measure_latency(model, "cpu", warmup=0, repeats=1), 0)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                benchmark(Path(temp) / "missing", device="cpu", warmup=0, repeats=1)
        with self.assertRaises(ValueError):
            measure_latency(model, "cpu", warmup=0, repeats=0)


if __name__ == "__main__":
    unittest.main()