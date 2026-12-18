# 测试图片全部建在临时目录里，用完自动清理，不碰仓库里的 data/
import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.config import CLASS_CN, SEED
from src.prepare_data import (LABEL_FIELDS, PHASH_THRESHOLD, STATS_FIELDS, collect, inspect,
                              near_duplicate_units, prepare, split_quotas)

CLASSES = sorted(CLASS_CN)
SPLITS = ("train", "val", "test")


def make_image(seed, size=64):
    array = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(array)


def build_raw(root, per_class=20):
    root = Path(root)
    for index, name in enumerate(CLASSES):
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(per_class):
            make_image(1000 * (index + 1) + i).save(folder / f"{name}_{i + 1:04d}.jpg", "JPEG", quality=95)
    return root


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return tuple(reader.fieldnames), list(reader)


def stats_row(output, class_name):
    _, rows = read_csv(Path(output) / "stats.csv")
    return next(row for row in rows if row["class_name"] == class_name)


class PrepareDataTest(unittest.TestCase):
    def test_normal_split(self):
        self.assertEqual(split_quotas(20), {"train": 14, "val": 3, "test": 3})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            before = {path: path.read_bytes() for path in source.rglob("*.jpg")}
            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertEqual(len(rows), 100)

            fields, table = read_csv(root / "out" / "labels.csv")
            self.assertEqual(fields, LABEL_FIELDS)
            self.assertEqual(len(table), 100)
            self.assertEqual(len({row["filepath"] for row in table}), 100)
            counts = Counter((row["class_name"], row["split"]) for row in table)
            for name in CLASSES:
                self.assertEqual([counts[(name, split)] for split in SPLITS], [14, 3, 3])
            for row in table:
                path = root / "out" / row["filepath"]
                self.assertTrue(path.is_file())
                self.assertEqual(row["class_cn"], CLASS_CN[row["class_name"]])
                self.assertEqual(row["filepath"], f"{row['split']}/{row['class_name']}/{path.name}")
                with Image.open(path) as image:
                    self.assertEqual((image.format, image.mode), ("JPEG", "RGB"))

            fields, stats = read_csv(root / "out" / "stats.csv")
            self.assertEqual(fields, STATS_FIELDS)
            self.assertEqual(len(stats), len(CLASSES))
            for row in stats:
                self.assertEqual(
                    [int(row[key]) for key in ("raw", "broken", "exact_duplicate", "near_group",
                                               "near_image", "valid", "train", "val", "test", "total")],
                    [20, 0, 0, 0, 0, 20, 14, 3, 3, 20])

            self.assertEqual({path: path.read_bytes() for path in source.rglob("*.jpg")}, before)

    def test_seed_reproducible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            prepare(source, root / "a", min_per_class=20, verbose=False)
            prepare(source, root / "b", min_per_class=20, verbose=False)
            prepare(source, root / "c", min_per_class=20, seed=SEED + 1, verbose=False)
            first = (root / "a" / "labels.csv").read_text(encoding="utf-8")
            self.assertEqual(first, (root / "b" / "labels.csv").read_text(encoding="utf-8"))
            self.assertNotEqual(first, (root / "c" / "labels.csv").read_text(encoding="utf-8"))

    def test_exact_duplicate_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            kept = source / "tanker" / "tanker_0001.jpg"
            (source / "tanker" / "tanker_0021.jpg").write_bytes(kept.read_bytes())
            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertEqual(len(rows), 100)
            row = stats_row(root / "out", "tanker")
            self.assertEqual(
                [int(row[key]) for key in ("raw", "exact_duplicate", "valid", "total")], [21, 1, 20, 20])

    def test_cross_class_exact_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            copy = source / "tugboat" / "tugboat_0021.jpg"
            copy.write_bytes((source / "tanker" / "tanker_0001.jpg").read_bytes())
            with self.assertRaises(ValueError) as caught:
                prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertIn("Cross-class exact duplicate", str(caught.exception))
            self.assertFalse((root / "out").exists())

    def test_cross_class_similar(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            picture = make_image(4242)
            picture.save(source / "tanker" / "tanker_0021.jpg", "JPEG", quality=95)
            picture.save(source / "tugboat" / "tugboat_0021.jpg", "JPEG", quality=60)
            with self.assertRaises(ValueError) as caught:
                prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertIn("Cross-class similar images", str(caught.exception))
            self.assertFalse((root / "out").exists())

    def test_broken_image(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            (source / "bulk_carrier" / "bulk_carrier_0021.jpg").write_bytes(b"not an image")
            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertEqual(len(rows), 100)
            row = stats_row(root / "out", "bulk_carrier")
            self.assertEqual([int(row[key]) for key in ("raw", "broken", "valid")], [21, 1, 20])
            with self.assertRaises(ValueError) as caught:
                prepare(source, root / "out2", min_per_class=21, verbose=False)
            self.assertIn("Not enough valid unique images", str(caught.exception))

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            (root / "out").mkdir()
            with self.assertRaises(FileExistsError):
                prepare(source, root / "out", min_per_class=20, verbose=False)
            with self.assertRaises(ValueError):
                prepare(source, source / "inside", min_per_class=20, verbose=False)
            self.assertEqual(list((root / "out").iterdir()), [])

    def test_similar_group_kept_together(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            picture = make_image(9999)
            picture.save(source / "tanker" / "tanker_0021.jpg", "JPEG", quality=95)
            picture.save(source / "tanker" / "tanker_0022.jpg", "JPEG", quality=60)
            records, broken, duplicates = inspect(collect(source))
            self.assertEqual((broken, duplicates), ([], []))
            mirror_pairs = []
            near_duplicate_units(records, PHASH_THRESHOLD, mirror_pairs)
            self.assertEqual(mirror_pairs, [])
            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            splits = {Path(row["filepath"]).stem: row["split"] for row in rows}
            self.assertEqual(splits["tanker_0021"], splits["tanker_0022"])
            row = stats_row(root / "out", "tanker")
            self.assertEqual(
                [int(row[key]) for key in ("near_group", "near_image", "valid")], [1, 2, 22])

    def test_mirror_duplicate_grouped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            picture = make_image(7777)
            picture.save(source / "tugboat" / "tugboat_0021.jpg", "JPEG", quality=95)
            ImageOps.mirror(picture).save(source / "tugboat" / "tugboat_0022.jpg", "JPEG", quality=95)
            records, broken, duplicates = inspect(collect(source))
            self.assertEqual((broken, duplicates), ([], []))
            by_name = {record["path"].name: record for record in records}
            # 只比原方向时距离超过阈值，旧逻辑会漏检这组镜像重复
            self.assertGreater(
                by_name["tugboat_0021.jpg"]["phash"] - by_name["tugboat_0022.jpg"]["phash"], PHASH_THRESHOLD)
            mirror_pairs = []
            near_duplicate_units(records, PHASH_THRESHOLD, mirror_pairs)
            self.assertEqual([(first.name, second.name) for first, second in mirror_pairs],
                             [("tugboat_0021.jpg", "tugboat_0022.jpg")])
            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            splits = {Path(row["filepath"]).stem: row["split"] for row in rows}
            self.assertEqual(splits["tugboat_0021"], splits["tugboat_0022"])
            row = stats_row(root / "out", "tugboat")
            self.assertEqual(
                [int(row[key]) for key in ("near_group", "near_image", "valid")], [1, 2, 22])


if __name__ == "__main__":
    unittest.main()
