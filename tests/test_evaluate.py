import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from src.config import CLASS_TO_IDX, PRED_FIELDS
from src.dataset import make_loader
from src.evaluate import (LABELS, SUMMARY_FIELDS, collect_predictions, compute_metrics,
                          evaluate, main)
from src.models import build_model


def make_val_split(root, per_class=1):
    """只在 val 下生成五类小图，不创建 test，证明评估不依赖测试集。"""
    for idx, name in enumerate(LABELS):
        folder = root / "val" / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            color = ((idx * 47) % 256, (i * 60 + 30) % 256, 120)
            Image.new("RGB", (32, 32), color).save(folder / f"{name}_{i}.jpg")


def save_checkpoint(path, data_root):
    path.parent.mkdir(parents=True, exist_ok=True)
    model = build_model("custom_cnn", pretrained=False)
    torch.save({
        "config": {"model": "custom_cnn", "data": str(data_root)},
        "class_to_idx": CLASS_TO_IDX,
        "epoch": 1,
        "model": model.state_dict(),
        "val_acc": 0.0,
    }, path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


class StubModel(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor(logits, dtype=torch.float32))

    def forward(self, images):
        return self.logits.unsqueeze(0).expand(images.shape[0], -1)


class EvaluateTest(unittest.TestCase):
    def test_known_metrics(self):
        a, b, c, d, e = LABELS
        true = [a, a, b, b, c, c, d, d, e, e]
        pred = [a, b, b, b, c, c, d, d, e, e]
        result = compute_metrics(true, pred)
        self.assertEqual(result["n_samples"], 10)
        self.assertAlmostEqual(result["accuracy"], 0.9)
        self.assertAlmostEqual(result["precision_macro"], 14 / 15)
        self.assertAlmostEqual(result["recall_macro"], 0.9)
        self.assertAlmostEqual(result["f1_macro"], 67 / 75)
        matrix = result["confusion_matrix"]
        self.assertEqual(matrix.shape, (5, 5))
        self.assertEqual(int(matrix.sum()), 10)
        self.assertEqual(int(matrix[0, 1]), 1)
        self.assertEqual(int(matrix[0, 0]), 1)
        per_class = {item["label"]: item for item in result["per_class"]}
        self.assertAlmostEqual(per_class[a]["precision"], 1.0)
        self.assertAlmostEqual(per_class[a]["recall"], 0.5)
        self.assertAlmostEqual(per_class[b]["precision"], 2 / 3)
        self.assertAlmostEqual(per_class[b]["recall"], 1.0)
        self.assertEqual(per_class[c]["support"], 2)

    def test_missing_class_zero_division(self):
        result = compute_metrics([LABELS[0]], [LABELS[1]])
        self.assertEqual(result["confusion_matrix"].shape, (5, 5))
        self.assertEqual(int(result["confusion_matrix"][0, 1]), 1)
        self.assertAlmostEqual(result["accuracy"], 0.0)
        self.assertAlmostEqual(result["precision_macro"], 0.0)
        self.assertAlmostEqual(result["recall_macro"], 0.0)
        self.assertAlmostEqual(result["f1_macro"], 0.0)
        with self.assertRaises(ValueError):
            compute_metrics([], [])

    def test_fixed_class_order(self):
        self.assertEqual(LABELS, ("bulk_carrier", "container_ship", "cruise_ship", "tanker", "tugboat"))
        self.assertEqual([CLASS_TO_IDX[name] for name in LABELS], [0, 1, 2, 3, 4])
        result = compute_metrics([LABELS[4]], [LABELS[0]])
        matrix = result["confusion_matrix"]
        self.assertEqual(matrix.shape, (5, 5))
        self.assertEqual(int(matrix[4, 0]), 1)
        self.assertEqual(int(matrix.sum()), 1)

    def test_prediction_fields_and_confidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "mock_data"
            make_val_split(data)
            loader = make_loader(data, "val", batch_size=2)
            logits = [0.0, 0.0, 2.0, 0.0, 0.0]
            expected = float(torch.softmax(torch.tensor(logits), dim=0).max())
            rows = collect_predictions(StubModel(logits), LABELS, loader, data)
            self.assertEqual(len(rows), 5)
            self.assertEqual(tuple(rows[0]), PRED_FIELDS)
            self.assertEqual([row["true_label"] for row in rows], list(LABELS))
            self.assertEqual({row["pred_label"] for row in rows}, {"cruise_ship"})
            for row, sample in zip(rows, loader.dataset.samples):
                relative = Path(sample[0]).resolve().relative_to(data.resolve()).as_posix()
                self.assertEqual(row["filepath"], relative)
                self.assertTrue(row["filepath"].startswith("val/"))
                self.assertAlmostEqual(row["confidence"], expected, places=6)
                self.assertTrue(0.0 <= row["confidence"] <= 1.0)

    def test_evaluate_val_only_and_summary_merge(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "mock_data"
            make_val_split(data)
            run = root / "run"
            save_checkpoint(run / "best.pth", data)
            out = root / "outputs"
            result = evaluate(run, data, "val", out, batch_size=2)
            self.assertFalse((data / "test").exists())
            self.assertEqual(result["model"], "custom_cnn")
            self.assertEqual(result["data"], "mock_data")
            self.assertEqual(result["n_samples"], 5)
            stem = "custom_cnn_mock_data_val"
            pred_path = out / "predictions" / f"{stem}_predictions.csv"
            per_class_path = out / "predictions" / f"{stem}_per_class_metrics.csv"
            fig_path = out / "figures" / f"{stem}_confusion_matrix.png"
            summary_path = out / "metrics_summary.csv"
            for path in (pred_path, per_class_path, fig_path, summary_path):
                self.assertTrue(path.exists(), path)
            fields, rows = read_csv(pred_path)
            self.assertEqual(tuple(fields), PRED_FIELDS)
            self.assertEqual(len(rows), 5)
            for row in rows:
                self.assertIn(row["true_label"], LABELS)
                self.assertIn(row["pred_label"], LABELS)
                self.assertGreaterEqual(float(row["confidence"]), 0.0)
                self.assertLessEqual(float(row["confidence"]), 1.0)
            fields, summary_rows = read_csv(summary_path)
            self.assertEqual(tuple(fields), SUMMARY_FIELDS)
            self.assertEqual(len(summary_rows), 1)
            self.assertAlmostEqual(float(summary_rows[0]["accuracy"]), result["accuracy"], places=6)
            self.assertEqual(summary_rows[0]["n_samples"], "5")
            self.assertEqual(result["confusion_matrix"].shape, (5, 5))
            with Image.open(fig_path) as image:
                self.assertEqual(image.format, "PNG")
                self.assertAlmostEqual(image.info["dpi"][0], 300, places=0)
            self.assertGreater(fig_path.stat().st_size, 8_000)
            evaluate(run, data, "val", out, model_name="other_cnn", batch_size=2)
            _, summary_rows = read_csv(summary_path)
            self.assertEqual(len(summary_rows), 2)
            evaluate(run, data, "val", out, batch_size=2)
            _, summary_rows = read_csv(summary_path)
            self.assertEqual(len(summary_rows), 2)

    def test_cli_and_invalid_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "mock_data"
            make_val_split(data)
            run = root / "run"
            save_checkpoint(run / "best.pth", data)
            out = root / "outputs"
            main(["--run", str(run), "--data", str(data), "--out", str(out),
                  "--model", "cli_cnn", "--data-name", "mock", "--batch-size", "2"])
            self.assertTrue((out / "predictions" / "cli_cnn_mock_val_predictions.csv").exists())
            self.assertTrue((out / "figures" / "cli_cnn_mock_val_confusion_matrix.png").exists())
            self.assertTrue((out / "metrics_summary.csv").exists())
            with self.assertRaises(ValueError):
                evaluate(run, data, "train", out)


if __name__ == "__main__":
    unittest.main()