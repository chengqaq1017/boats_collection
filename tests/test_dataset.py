# Day 5 消融 B：--no-aug 开关测试（合成小图建在临时目录，自动清理，不碰仓库 data/）
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import CLASS_TO_IDX, SEED
from src.dataset import make_loader, transform
from src.train import train

ROOT = Path(__file__).resolve().parents[1]
AUG_OPS = ["RandomResizedCrop", "RandomHorizontalFlip", "RandomRotation", "ColorJitter", "ToTensor", "Normalize"]
PLAIN_OPS = ["Resize", "CenterCrop", "ToTensor", "Normalize"]


def op_names(pipeline):
    return [type(op).__name__ for op in pipeline.transforms]


def make_image(seed, size=120):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8))


def make_tiny_data(root, per_class=2):
    root = Path(root)
    for index, label in enumerate(CLASS_TO_IDX):
        for split, count in (("train", per_class), ("val", 1)):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                make_image(100 * index + i + (0 if split == "train" else 50)).save(folder / f"{i}.jpg")
    return root


class DatasetAugmentTest(unittest.TestCase):
    def test_default_transforms_unchanged(self):
        # 不传 augment 时默认与原来完全一致：训练集带随机增强，验证集用 Resize+CenterCrop
        self.assertEqual(op_names(transform(training=True)), AUG_OPS)
        self.assertEqual(op_names(transform(training=False)), PLAIN_OPS)
        self.assertEqual(op_names(transform(True, True)), AUG_OPS)
        self.assertEqual(op_names(transform(False, True)), PLAIN_OPS)

    def test_no_aug_train_transform_matches_val(self):
        image = make_image(7)
        plain = transform(training=True, augment=False)
        evaluation = transform(training=False)
        self.assertEqual(op_names(plain), PLAIN_OPS)
        # 关闭增强后：训练集变换与验证集逐像素一致，且同一张图多次读取结果相同
        first = plain(image)
        self.assertTrue(torch.equal(first, evaluation(image)))
        self.assertTrue(torch.equal(first, plain(image)))
        # 默认训练变换仍保留随机增强：同一张图多次读取不再保证相同
        augmented = transform(training=True)
        samples = [augmented(image) for _ in range(4)]
        self.assertTrue(any(not torch.equal(samples[0], other) for other in samples[1:]))

    def test_make_loader_augment_switch(self):
        with tempfile.TemporaryDirectory() as temp:
            data = make_tiny_data(Path(temp) / "data")
            default_loader = make_loader(data, "train", 2)
            plain_loader = make_loader(data, "train", 2, augment=False)
            val_loader = make_loader(data, "val", 2)
            self.assertEqual(op_names(default_loader.dataset.transform), AUG_OPS)
            self.assertEqual(op_names(plain_loader.dataset.transform), PLAIN_OPS)
            self.assertEqual(op_names(val_loader.dataset.transform), PLAIN_OPS)
            images, targets = next(iter(plain_loader))
            self.assertEqual(tuple(images.shape), (2, 3, 224, 224))
            self.assertEqual(len(targets), 2)
            # 混淆参数校验不受影响
            with self.assertRaises(ValueError):
                make_loader(data, "other", 2)

    def test_train_accepts_augment_config_and_old_config(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = make_tiny_data(root / "data")
            for name, extra in (("default_no_key", {}), ("no_aug", {"augment": False})):
                with self.subTest(config=name):
                    folder = root / name
                    config = dict(data=str(data), model="custom_cnn", pretrained=False, epochs=1,
                                  batch_size=5, workers=0, amp=False, seed=SEED, lr=1e-3, **extra)
                    history = train(config, folder, device)
                    self.assertEqual(len(history), 1)
                    self.assertTrue(all(math.isfinite(v) for v in history[0].values()))
                    checkpoint = torch.load(folder / "best.pth", map_location="cpu", weights_only=True)
                    self.assertIs(checkpoint["config"].get("augment", True), extra.get("augment", True))

    def test_cli_no_aug_flag(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = make_tiny_data(root / "data")
            for flag, expected in ((["--no-aug"], False), ([], True)):
                with self.subTest(flag=flag or "default"):
                    run = root / ("run_no_aug" if flag else "run_default")
                    cmd = [sys.executable, "-m", "src.train", "--model", "custom_cnn", "--data", str(data),
                           "--run", str(run), "--epochs", "1", "--batch-size", "5", "--workers", "0",
                           "--no-amp", "--device", "cpu"] + flag
                    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
                    self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
                    checkpoint = torch.load(run / "best.pth", map_location="cpu", weights_only=True)
                    self.assertIs(checkpoint["config"]["augment"], expected)


if __name__ == "__main__":
    unittest.main()