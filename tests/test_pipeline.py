import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import CLASS_TO_IDX, LOG_FIELDS, SEED
from src.dataset import make_loader
from src.predict import load_model, predict
from src.train import train


class PipelineTest(unittest.TestCase):
    def test_pipeline(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(torch.cuda.get_device_name() if device.type == "cuda" else "CPU")
        rng = np.random.default_rng(SEED)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split, count in (("train", 2), ("val", 1)):
                for label in CLASS_TO_IDX:
                    directory = root / split / label
                    directory.mkdir(parents=True)
                    for i in range(count):
                        image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
                        Image.fromarray(image).save(directory / f"{i}.jpg")
            for name in ("custom_cnn", "resnet18"):
                with self.subTest(model=name):
                    folder = root / name
                    config = dict(data=temp, model=name, pretrained=name == "resnet18",
                                  epochs=2, batch_size=5, workers=0, amp=True, seed=SEED,
                                  lr=1e-4 if name == "resnet18" else 1e-3)
                    train(config, folder, device, stop_after=1)
                    history = train(None, folder, device, resume=True)
                    with (folder / "history.csv").open(newline="") as stream:
                        records = csv.DictReader(stream)
                        self.assertEqual(records.fieldnames, list(LOG_FIELDS))
                        self.assertEqual([row["epoch"] for row in records], ["1", "2"])
                    self.assertTrue(all(math.isfinite(v) for row in history for v in row.values()))
                    best = torch.load(folder / "best.pth", weights_only=True, map_location="cpu")
                    self.assertEqual(best["val_acc"], max(r["val_acc"] for r in history))
                    model, labels = load_model(folder / "best.pth", device)
                    scores = predict(model, labels, root / "val/tanker/0.jpg")
                    self.assertEqual(set(scores), set(CLASS_TO_IDX))
                    self.assertAlmostEqual(sum(scores.values()), 1, places=5)
                    print(name, "prediction OK", flush=True)
            (root / "val/tanker").rename(root / "val/other")
            with self.assertRaises(ValueError):
                make_loader(root, "val", 5)
