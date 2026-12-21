import csv
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from src.config import LOG_FIELDS, PRED_FIELDS
from src.visualize import (main, pick_prediction_samples, place_point_labels, plot_history,
                           plot_prediction_samples, read_history, read_predictions)

MOCK_ROWS = [
    (1, 1.65, 0.25, 1.60, 0.20, 0.001),
    (2, 1.42, 0.45, 1.51, 0.40, 0.0005),
    (3, 1.30, 0.55, 1.45, 0.45, 0.0003),
    (4, 1.21, 0.60, 1.40, 0.50, 0.0001),
]


class VisualizeTest(unittest.TestCase):
    def test_plot_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            csv_path = root / "history.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(LOG_FIELDS)
                writer.writerows(MOCK_ROWS)
            history = read_history(csv_path)
            self.assertEqual(len(history), len(MOCK_ROWS))
            self.assertEqual(history[0]["epoch"], 1.0)
            paths = plot_history(history, root / "figures", "mock_cnn_mock", mock=True)
            self.assertEqual([p.name for p in paths], ["mock_cnn_mock_loss.png", "mock_cnn_mock_acc.png"])
            for path in paths:
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 20_000)
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertGreater(image.size[0], 1000)
                    self.assertAlmostEqual(image.info["dpi"][0], 300, places=0)

    def test_cli_aliases(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            run.mkdir()
            with (run / "history.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(LOG_FIELDS)
                writer.writerows(MOCK_ROWS)
            main(["--history", str(run), "--output", str(root / "figures"),
                  "--model", "mock_cnn", "--data", "mock", "--mock"])
            for name in ("mock_cnn_mock_loss.png", "mock_cnn_mock_acc.png"):
                self.assertTrue((root / "figures" / name).exists())

    def test_bad_history(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "history.csv"
            path.write_text("epoch,train_loss\n1,1.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_history(path)
            path.write_text(",".join(LOG_FIELDS) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_history(path)

    def test_model_comparison_and_tradeoff(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary = root / "metrics_summary.csv"
            fields = ["model", "data", "split", "n_samples", "accuracy",
                      "precision_macro", "recall_macro", "f1_macro"]
            with summary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerow(["custom_cnn", "mock", "val", 15, "0.20", "0.10", "0.20", "0.13"])
                writer.writerow(["resnet18", "mock", "val", 15, "0.80", "0.78", "0.80", "0.79"])
            bench = root / "benchmark_summary_cpu.csv"
            with bench.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["model", "device", "n_params", "params_m", "weight_mb",
                                 "latency_ms", "warmup", "repeats", "checkpoint"])
                writer.writerow(["custom_cnn", "CPU", 392000, "0.3920", "1.50", "5.0", 1, 2, "x"])
                writer.writerow(["resnet18", "CPU", 11170000, "11.1700", "42.80", "25.0", 1, 2, "y"])
            figures = root / "figures"
            paths = main(["--summary", str(summary), "--benchmark", str(bench),
                          "--out", str(figures), "--stem", "compare_mock_val"])
            self.assertEqual([p.name for p in paths],
                             ["compare_mock_val_accuracy_f1.png", "compare_mock_val_tradeoff.png"])
            for path in paths:
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 10_000)
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertAlmostEqual(image.info["dpi"][0], 300, places=0)

    def test_prediction_sample_figures(self):
        labels = ["bulk_carrier", "container_ship", "cruise_ship", "tanker", "tugboat"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            rows = []
            for idx, name in enumerate(labels):
                folder = data / "val" / name
                folder.mkdir(parents=True)
                image_path = folder / f"{name}_1.jpg"
                Image.new("RGB", (64, 48), (idx * 40, 80, 120)).save(image_path)
                rows.append({"filepath": f"val/{name}/{name}_1.jpg", "true_label": name,
                             "pred_label": name, "confidence": 0.9 - idx * 0.05})
            wrong_image = data / "val" / "tanker" / "tanker_wrong.jpg"
            Image.new("RGB", (64, 48), (200, 60, 60)).save(wrong_image)
            rows.append({"filepath": "val/tanker/tanker_wrong.jpg", "true_label": "tanker",
                         "pred_label": "bulk_carrier", "confidence": 0.88})
            rows.append({"filepath": "val/tanker/tanker_1.jpg", "true_label": "tugboat",
                         "pred_label": "tanker", "confidence": 0.60})
            correct, wrong = pick_prediction_samples(rows, correct_per_class=1, wrong_max=4)
            self.assertEqual([row["true_label"] for row in correct], labels)
            self.assertTrue(all(row["true_label"] == row["pred_label"] for row in correct))
            self.assertEqual(len(wrong), 2)
            self.assertEqual(wrong[0]["confidence"], 0.88)
            pred_path = root / "preds" / "mock_val_predictions.csv"
            pred_path.parent.mkdir(parents=True)
            with pred_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(PRED_FIELDS)
                for row in rows:
                    writer.writerow([row[name] for name in PRED_FIELDS])
            parsed = read_predictions(pred_path)
            self.assertEqual(len(parsed), len(rows))
            figures = root / "figures"
            paths = plot_prediction_samples(parsed, data, figures, "mock_val")
            self.assertEqual([p.name for p in paths],
                             ["mock_val_correct_samples.png", "mock_val_wrong_samples.png"])
            for path in paths:
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 10_000)
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertAlmostEqual(image.info["dpi"][0], 300, places=0)
            # 没有错分时也输出说明占位图
            paths = plot_prediction_samples(rows[:5], data, figures, "all_correct")
            self.assertTrue(paths[1].exists())

    def test_bad_summary_or_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "metrics_summary.csv"
            path.write_text("model,accuracy\ncustom_cnn,0.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                main(["--summary", str(path), "--out", str(root / "figures")])
            path = root / "bad_predictions.csv"
            path.write_text("filepath,true_label\nx.jpg,tanker\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_predictions(path)

    def test_place_point_labels_inside_and_no_overlap(self):
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        points = [(0.48, 0.6838), (1.95, 0.9485), (5.08, 0.9485), (6.61, 0.9412)]
        labels = ["custom_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"]
        ax.scatter([p[0] for p in points], [p[1] for p in points])
        ax.set_xlim(0.0, 8.0)
        ax.set_ylim(0.62, 1.0)
        annotations = place_point_labels(ax, points, labels)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_box = ax.get_window_extent(renderer)
        boxes = [annotation.get_window_extent(renderer) for annotation in annotations]
        for box in boxes:
            self.assertGreaterEqual(box.x0, axes_box.x0)
            self.assertLessEqual(box.x1, axes_box.x1)
            self.assertGreaterEqual(box.y0, axes_box.y0)
            self.assertLessEqual(box.y1, axes_box.y1)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                self.assertFalse(boxes[i].overlaps(boxes[j]))
        plt.close(fig)

    def test_ablation_comparison_chart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary = root / "metrics_summary.csv"
            fields = ["model", "data", "split", "n_samples", "accuracy",
                      "precision_macro", "recall_macro", "f1_macro"]
            with summary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerow(["resnet18", "full_v1", "test", 136, "0.9485", "0.948", "0.948", "0.947"])
                writer.writerow(["resnet18_scratch", "full_v1", "test", 136, "0.7000", "0.690", "0.700", "0.695"])
                writer.writerow(["resnet18_noaug", "full_v1", "test", 136, "0.9200", "0.918", "0.920", "0.919"])
            out = root / "figures"
            paths = main(["--summary", str(summary), "--out", str(out), "--ablation"])
            self.assertEqual([p.name for p in paths], ["ablation_full_v1_test_accuracy_f1.png"])
            self.assertTrue(paths[0].exists())
            self.assertGreater(paths[0].stat().st_size, 10_000)
            with Image.open(paths[0]) as image:
                self.assertEqual(image.format, "PNG")
                self.assertAlmostEqual(image.info["dpi"][0], 300, places=0)
            # 消融模式不生成权衡散点图
            self.assertFalse((out / "ablation_full_v1_test_tradeoff.png").exists())


if __name__ == "__main__":
    unittest.main()