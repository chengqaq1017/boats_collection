import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.config import LOG_FIELDS
from src.visualize import main, plot_history, read_history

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


if __name__ == "__main__":
    unittest.main()