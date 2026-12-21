import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T

from src.config import CLASS_TO_IDX
from src.gradcam import (compute_gradcam, find_target_layer, gradcam_overlay,
                         plot_gradcam_grid, main)
from src.models import MODELS, build_model

EXPECTED_CHANNELS = {"custom_cnn": 256, "resnet18": 512,
                     "mobilenet_v2": 1280, "efficientnet_b0": 1280}
LABELS = tuple(sorted(CLASS_TO_IDX, key=CLASS_TO_IDX.get))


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

    def test_overlay_aligned_to_model_view(self):
        # 长宽比悬殊的图片：展示底图应与模型实际 Resize(256)+CenterCrop(224) 裁剪视野 1:1 一致
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image_path = root / "wide.jpg"
            pixels = np.arange(120 * 320 * 3, dtype=np.uint8).reshape(120, 320, 3)
            Image.fromarray(pixels).save(image_path)
            model = build_model("custom_cnn", pretrained=False).eval()
            original, overlay, info = gradcam_overlay(image_path, model, LABELS, class_idx=4)
            self.assertEqual(original.shape, (224, 224, 3))
            self.assertEqual(overlay.shape, (224, 224, 3))
            with Image.open(image_path) as raw:
                expected_view = T.CenterCrop(224)(T.Resize(256)(raw.convert("RGB")))
            expected = np.asarray(expected_view, dtype=np.float32) / 255.0
            np.testing.assert_allclose(original, expected)
            self.assertEqual(info["target_label"], "tugboat")

    def test_cli_batch_grid_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save_checkpoint(root / "run" / "best.pth", root)
            # 只用 val（五类各一张，长宽比各不相同），不创建 test
            image_paths = []
            for idx, label in enumerate(LABELS):
                folder = root / "val" / label
                folder.mkdir(parents=True)
                image_path = folder / f"{label}_sample.jpg"
                size = (320, 120) if idx % 2 == 0 else (160, 260)
                Image.new("RGB", size, (40 + idx * 30, 90, 150)).save(image_path)
                image_paths.append(str(image_path))
            out = root / "figures"
            paths = main(["--run", str(root / "run"), "--image", *image_paths,
                          "--out", str(out), "--device", "cpu", "--grid"])
            self.assertEqual(len(paths), 6)
            self.assertEqual(paths[-1].name, "custom_cnn_gradcam_grid.png")
            for path in paths:
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 10_000)
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertAlmostEqual(image.info["dpi"][0], 300, places=0)
            self.assertEqual(paths[0].name, "custom_cnn_bulk_carrier_sample_gradcam.png")
            # 空结果拼接应报错
            with self.assertRaises(ValueError):
                plot_gradcam_grid([], root / "empty.png")


if __name__ == "__main__":
    unittest.main()