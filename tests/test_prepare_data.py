# 测试图片全部建在临时目录里，用完自动清理，不碰仓库里的 data/
import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.config import CLASS_CN, SEED
from src.prepare_data import (LABEL_FIELDS, PHASH_THRESHOLD, REVIEW_CROSS_SIMILAR,
                              REVIEW_EXACT_CROSS, REVIEW_FIELDS, REVIEW_MIRROR_GROUP,
                              REVIEW_SAME_GROUP, STATS_FIELDS, collect, inspect,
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
    # utf-8-sig 同时兼容普通 utf-8 文件和带 BOM 的 review.csv
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return tuple(reader.fieldnames), list(reader)


def read_review(output):
    fields, rows = read_csv(Path(output) / "review.csv")
    return fields, rows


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

            # 无冲突时待复核清单也要生成，只含表头
            fields, review = read_review(root / "out")
            self.assertEqual(fields, REVIEW_FIELDS)
            self.assertEqual(review, [])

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
            self.assertEqual((root / "a" / "stats.csv").read_text(encoding="utf-8"),
                             (root / "b" / "stats.csv").read_text(encoding="utf-8"))
            self.assertEqual((root / "a" / "review.csv").read_bytes(), (root / "b" / "review.csv").read_bytes())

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
            _, review = read_review(root / "out")
            self.assertEqual(review, [])

    def test_cross_class_exact_duplicate(self):
        # Day 3 起跨类别完全重复不再报错中断，而是写入 review.csv 待数据组确认（不删图、不改标签）
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            original = source / "tanker" / "tanker_0001.jpg"
            copy = source / "tugboat" / "tugboat_0021.jpg"
            copy.write_bytes(original.read_bytes())
            before = {path: path.read_bytes() for path in source.rglob("*.jpg")}

            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            # 跨类别完全重复不删除、不改标签：101 张全部进 labels，原始图片也不动
            self.assertEqual(len(rows), 101)
            splits = {Path(row["filepath"]).stem: row for row in rows}
            self.assertIn("tanker_0001", splits)
            self.assertIn("tugboat_0021", splits)
            self.assertEqual(splits["tanker_0001"]["class_name"], "tanker")
            self.assertEqual(splits["tugboat_0021"]["class_name"], "tugboat")
            # 疑似重复对在候选划分里放在同一个 split，避免跨集合泄漏
            self.assertEqual(splits["tanker_0001"]["split"], splits["tugboat_0021"]["split"])

            fields, review = read_review(root / "out")
            self.assertEqual(fields, REVIEW_FIELDS)
            self.assertEqual(len(review), 1)
            item = review[0]
            self.assertEqual(item["冲突类型"], REVIEW_EXACT_CROSS)
            self.assertEqual((item["文件名A"], item["类别A"]), ("tanker_0001.jpg", CLASS_CN["tanker"]))
            self.assertEqual((item["文件名B"], item["类别B"]), ("tugboat_0021.jpg", CLASS_CN["tugboat"]))
            self.assertEqual({path: path.read_bytes() for path in source.rglob("*.jpg")}, before)

    def test_cross_class_similar(self):
        # Day 3 起跨类别近似不再报错中断，而是写入 review.csv 待数据组确认（不删图、不改标签）
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            picture = make_image(4242)
            picture.save(source / "tanker" / "tanker_0021.jpg", "JPEG", quality=95)
            picture.save(source / "tugboat" / "tugboat_0021.jpg", "JPEG", quality=60)

            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertEqual(len(rows), 102)
            splits = {Path(row["filepath"]).stem: row for row in rows}
            self.assertEqual(splits["tanker_0021"]["split"], splits["tugboat_0021"]["split"])

            _, review = read_review(root / "out")
            self.assertEqual(len(review), 1)
            item = review[0]
            self.assertEqual(item["冲突类型"], REVIEW_CROSS_SIMILAR)
            self.assertEqual((item["文件名A"], item["类别A"]), ("tanker_0021.jpg", CLASS_CN["tanker"]))
            self.assertEqual((item["文件名B"], item["类别B"]), ("tugboat_0021.jpg", CLASS_CN["tugboat"]))
            self.assertLessEqual(int(item["镜像pHash距离"]), PHASH_THRESHOLD)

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
            self.assertIn("Acceptance check failed", str(caught.exception))
            self.assertIn("bulk_carrier shortage 1 (valid 20, need >= 21)", str(caught.exception))
            self.assertFalse((root / "out2").exists())

    def test_acceptance_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            with self.assertRaises(ValueError) as caught:
                prepare(source, root / "out_max", min_per_class=20, max_per_class=19, verbose=False)
            self.assertIn("bulk_carrier excess 1 (valid 20, need <= 19)", str(caught.exception))
            self.assertFalse((root / "out_max").exists())
            with self.assertRaises(ValueError) as caught:
                prepare(source, root / "out_total", min_per_class=20, min_total=101, verbose=False)
            self.assertIn("total shortage 1 (valid 100, need >= 101)", str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                prepare(source, root / "out_max_total", min_per_class=20, max_total=99, verbose=False)
            self.assertIn("total excess 1 (valid 100, need <= 99)", str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                prepare(source, root / "out_split", min_per_class=20, verbose=False,
                        min_splits={"train": 71, "val": 15, "test": 15})
            self.assertIn("train split shortage 1 (got 70, need >= 71)", str(caught.exception))
            # 刚好卡在边界上应当通过
            rows = prepare(source, root / "ok", min_per_class=20, max_per_class=20, min_total=100,
                           max_total=100, min_splits={"train": 70, "val": 15, "test": 15}, verbose=False)
            self.assertEqual(len(rows), 100)

    def test_exif_orientation_and_rgb(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            # 80×40 的 RGB 图带 EXIF Orientation=6（需顺时针旋转 90°），输出应校正成 40×80
            wide = Image.new("RGB", (80, 40), (200, 30, 30))
            exif = Image.Exif()
            exif[0x0112] = 6
            wide.save(source / "bulk_carrier" / "bulk_carrier_0021.jpg", "JPEG", quality=95, exif=exif.tobytes())
            # RGBA 的 PNG 也要能正常转成 RGB 并输出 JPEG
            make_image(5555).convert("RGBA").save(source / "tanker" / "tanker_0021.png", "PNG")
            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertEqual(len(rows), 102)
            by_name = {Path(row["filepath"]).name: row for row in rows}
            with Image.open(root / "out" / by_name["bulk_carrier_0021.jpg"]["filepath"]) as image:
                self.assertEqual((image.format, image.mode), ("JPEG", "RGB"))
                self.assertEqual(image.size, (40, 80))
            with Image.open(root / "out" / by_name["tanker_0021.jpg"]["filepath"]) as image:
                self.assertEqual((image.format, image.mode), ("JPEG", "RGB"))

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
            records, broken, duplicates, cross_exact = inspect(collect(source))
            self.assertEqual((broken, duplicates, cross_exact), ([], [], []))
            mirror_pairs = []
            near_duplicate_units(records, PHASH_THRESHOLD, mirror_pairs)
            self.assertEqual(mirror_pairs, [])
            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            splits = {Path(row["filepath"]).stem: row["split"] for row in rows}
            self.assertEqual(splits["tanker_0021"], splits["tanker_0022"])
            row = stats_row(root / "out", "tanker")
            self.assertEqual(
                [int(row[key]) for key in ("near_group", "near_image", "valid")], [1, 2, 22])
            _, review = read_review(root / "out")
            self.assertEqual(len(review), 1)
            item = review[0]
            self.assertEqual(item["冲突类型"], REVIEW_SAME_GROUP)
            self.assertEqual((item["文件名A"], item["类别A"]), ("tanker_0021.jpg", CLASS_CN["tanker"]))
            self.assertEqual((item["文件名B"], item["类别B"]), ("tanker_0022.jpg", CLASS_CN["tanker"]))
            self.assertIn("同组共2张", item["处理建议"])

    def test_mirror_duplicate_grouped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            picture = make_image(7777)
            picture.save(source / "tugboat" / "tugboat_0021.jpg", "JPEG", quality=95)
            ImageOps.mirror(picture).save(source / "tugboat" / "tugboat_0022.jpg", "JPEG", quality=95)
            records, broken, duplicates, cross_exact = inspect(collect(source))
            self.assertEqual((broken, duplicates, cross_exact), ([], [], []))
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
            _, review = read_review(root / "out")
            self.assertEqual(len(review), 1)
            item = review[0]
            self.assertEqual(item["冲突类型"], REVIEW_MIRROR_GROUP)
            self.assertEqual((item["文件名A"], item["文件名B"]), ("tugboat_0021.jpg", "tugboat_0022.jpg"))
            self.assertIn("疑似水平镜像", item["处理建议"])

    def test_review_contains_all_conflict_types(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_raw(root / "raw")
            # 同类近似组（油轮 0021/0022）
            picture = make_image(9999)
            picture.save(source / "tanker" / "tanker_0021.jpg", "JPEG", quality=95)
            picture.save(source / "tanker" / "tanker_0022.jpg", "JPEG", quality=60)
            # 镜像疑似组（客船 0021/0022）
            picture = make_image(7777)
            picture.save(source / "cruise_ship" / "cruise_ship_0021.jpg", "JPEG", quality=95)
            ImageOps.mirror(picture).save(source / "cruise_ship" / "cruise_ship_0022.jpg", "JPEG", quality=95)
            # 跨类别 pHash 近似（集装箱 0021 / 拖轮 0021）
            picture = make_image(4242)
            picture.save(source / "container_ship" / "container_ship_0021.jpg", "JPEG", quality=95)
            picture.save(source / "tugboat" / "tugboat_0021.jpg", "JPEG", quality=60)
            # 跨类别完全重复（散货 0001 的副本放进油轮）
            (source / "tanker" / "tanker_0023.jpg").write_bytes(
                (source / "bulk_carrier" / "bulk_carrier_0001.jpg").read_bytes())

            rows = prepare(source, root / "out", min_per_class=20, verbose=False)
            self.assertEqual(len(rows), 107)
            splits = {Path(row["filepath"]).stem: row["split"] for row in rows}
            # 同类近似组、镜像组、跨类别疑似重复对都不拆开
            self.assertEqual(splits["tanker_0021"], splits["tanker_0022"])
            self.assertEqual(splits["cruise_ship_0021"], splits["cruise_ship_0022"])
            self.assertEqual(splits["container_ship_0021"], splits["tugboat_0021"])
            self.assertEqual(splits["bulk_carrier_0001"], splits["tanker_0023"])

            _, review = read_review(root / "out")
            kinds = Counter(item["冲突类型"] for item in review)
            self.assertEqual(set(kinds), {REVIEW_EXACT_CROSS, REVIEW_CROSS_SIMILAR,
                                          REVIEW_SAME_GROUP, REVIEW_MIRROR_GROUP})
            self.assertEqual([item["编号"] for item in review], [f"R{i:03d}" for i in range(1, len(review) + 1)])
            exact = next(item for item in review if item["冲突类型"] == REVIEW_EXACT_CROSS)
            self.assertEqual((exact["文件名A"], exact["类别A"]), ("bulk_carrier_0001.jpg", CLASS_CN["bulk_carrier"]))
            self.assertEqual((exact["文件名B"], exact["类别B"]), ("tanker_0023.jpg", CLASS_CN["tanker"]))


if __name__ == "__main__":
    unittest.main()