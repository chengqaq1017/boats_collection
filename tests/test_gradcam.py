import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from src.config import CLASS_TO_IDX
from src.gradcam import compute_gradcam, find_target_layer, gradcam_overlay, main
from src.models import MODELS, build_model

EXPECTED_CHANNELS = {"custom_cnn": 256, "resnet18": 512,
                     "mobilenet_v2": 1280, "efficientnet_b0": 1280}


class GradCamTest(unittest.TestCase):
    def test_target_layer_all_models(self):
        self.assertEqual(set(MODELS), set(EXPECTED_CHANNELS))
        for name in MODELS:
            with self.subTest(model=name):
                model = build_model(name, pretrained=False).eval()
                layer = find_target_layer(model)
                self.assertIsInstance(layer, nn.Conv2d)
                self.assertEqual(layer.out_channels, EXPECTED_CHANNELS[name])

    def test_gradcam_shape_and_range_all_models(self):
        torch.manual_seed(0)
        for name in ("custom_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"):
            with self.subTest(model=name):
                model = build_model(name, pretrained=False).eval()
                layer = find_target_layer(model)
                image = torch.randn(3, 224, 224)
                cam, target, probs = compute_gradcam(model, image, layer, class_idx=0)
                self.assertEqual(tuple(cam.shape), (224, 224))
                self.assertTrue(torch.isfinite(cam).all())
                self.assertGreaterEqual(float(cam.min()), 0.0)
                self.assertAlmostEqual(float(cam.max()), 1.0, places=4)
                self.assertEqual(target, 0)
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)

    def test_cli_outputs_compare_figure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = build_model("custom_cnn", pretrained=False)
            run = root / "run"
            run.mkdir()
            torch.save({
                "config": {"model": "custom_cnn", "data": str(root)},
                "class_to_idx": CLASS_TO_IDX,
                "epoch": 1,
                "model": model.state_dict(),
                "val_acc": 0.0,
            }, run / "best.pth")
            # 只用 val，不创建 test
            image_path = root / "val" / "tanker" / "sample.jpg"
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (240, 180), (80, 120, 160)).save(image_path)
            out = root / "figures"
            paths = main(["--run", str(run), "--image", str(image_path),
                          "--out", str(out), "--device", "cpu"])
            self.assertEqual(len(paths), 1)
            path = Path(paths[0])
            self.assertTrue(path.exists())
            self.assertEqual(path.name, "custom_cnn_sample_gradcam.png")
            self.assertGreater(path.stat().st_size, 10_000)
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
                self.assertAlmostEqual(image.info["dpi"][0], 300, places=0)
            # 指定目标类别与默认预测类别都能正常运行
            original, overlay, info = gradcam_overlay(
                image_path, build_model("custom_cnn", pretrained=False).eval(),
                sorted(CLASS_TO_IDX, key=CLASS_TO_IDX.get), class_idx=4)
            self.assertEqual(original.shape[:2], (180, 240))
            self.assertEqual(overlay.shape, original.shape)
            self.assertEqual(info["target_label"], "tugboat")


if __name__ == "__main__":
    unittest.main()