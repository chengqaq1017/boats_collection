import importlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights, MobileNet_V2_Weights

from src.config import CLASS_TO_IDX, SEED
from src.models import MODELS, build_model
from src.predict import load_model
from src.train import train


class ModelsTest(unittest.TestCase):
    def test_models_registered(self):
        self.assertEqual(set(MODELS), {"custom_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"})

    def test_offline_build_and_forward(self):
        classes = len(CLASS_TO_IDX)
        images = torch.randn(2, 3, 224, 224)
        # pretrained=False 时绝不能触网：把下载入口直接替换成报错
        with mock.patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("network access")):
            for name in MODELS:
                with self.subTest(model=name):
                    model = build_model(name, pretrained=False).eval()
                    with torch.no_grad():
                        logits = model(images)
                    self.assertEqual(tuple(logits.shape), (2, classes))
                    self.assertTrue(torch.isfinite(logits).all())

    def test_pretrained_flag_selects_imagenet_weights(self):
        # 不打补丁直接 pretrained=True 会联网下载权重，这里用替身函数确认传入的确实是 ImageNet 默认权重
        mobilenet_module = importlib.import_module("src.models.mobilenet")
        efficientnet_module = importlib.import_module("src.models.efficientnet")
        torchvision_models = importlib.import_module("torchvision.models")
        classes = len(CLASS_TO_IDX)

        def fake_mobilenet(weights=None, progress=True):
            return torchvision_models.mobilenet_v2(weights=None)

        def fake_efficientnet(weights=None, progress=True):
            return torchvision_models.efficientnet_b0(weights=None)

        with mock.patch.object(mobilenet_module, "_mobilenet_v2", side_effect=fake_mobilenet) as patched:
            model = build_model("mobilenet_v2", pretrained=True)
        self.assertIs(patched.call_args.kwargs["weights"], MobileNet_V2_Weights.DEFAULT)
        self.assertEqual(model.classifier[-1].out_features, classes)

        with mock.patch.object(efficientnet_module, "_efficientnet_b0", side_effect=fake_efficientnet) as patched:
            model = build_model("efficientnet_b0", pretrained=True)
        self.assertIs(patched.call_args.kwargs["weights"], EfficientNet_B0_Weights.DEFAULT)
        self.assertEqual(model.classifier[-1].out_features, classes)

    def test_invalid_names(self):
        with self.assertRaises(ValueError):
            build_model("custom_cnn", pretrained=True)
        with self.assertRaises(ValueError):
            build_model("unknown_model", pretrained=False)

    def test_train_entry_starts_new_models(self):
        device = torch.device("cpu")
        rng = np.random.default_rng(SEED)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split, count in (("train", 2), ("val", 1)):
                for label in CLASS_TO_IDX:
                    directory = root / "data" / split / label
                    directory.mkdir(parents=True)
                    for i in range(count):
                        image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                        Image.fromarray(image).save(directory / f"{i}.jpg")
            for name in ("mobilenet_v2", "efficientnet_b0"):
                with self.subTest(model=name):
                    folder = root / name
                    config = dict(data=str(root / "data"), model=name, pretrained=False,
                                  epochs=2, batch_size=5, workers=0, amp=False, seed=SEED, lr=1e-3)
                    history = train(config, folder, device, stop_after=1)
                    self.assertEqual(len(history), 1)
                    self.assertTrue(all(math.isfinite(v) for v in history[0].values()))
                    self.assertTrue((folder / "best.pth").is_file())
                    # 新模型的 checkpoint 能被统一加载入口读回（离线，不重新下载权重）
                    model, labels = load_model(folder / "best.pth", device)
                    self.assertEqual(set(labels), set(CLASS_TO_IDX))


if __name__ == "__main__":
    unittest.main()