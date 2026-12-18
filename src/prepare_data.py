import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

from .config import CLASS_CN, SEED, SPLIT_RATIOS

LABEL_FIELDS = ("filepath", "class_name", "class_cn", "split")
STATS_FIELDS = ("class_name", "class_cn", "raw", "broken", "exact_duplicate",
                "near_group", "near_image", "valid", "train", "val", "test", "total")
SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PHASH_THRESHOLD = 8
MIN_PER_CLASS = 20


def load_rgb(path):
    with Image.open(path) as image:
        image.load()
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def collect(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Input folder not found: {root}")
    missing = [name for name in sorted(CLASS_CN) if not (root / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing class folders: {', '.join(missing)}")
    ignored = sorted(p.name for p in root.iterdir()
                     if p.is_dir() and p.name not in CLASS_CN and not p.name.startswith("."))
    if ignored:
        print(f"ignored unrelated folders: {', '.join(ignored)}")
    groups = {}
    for name in sorted(CLASS_CN):
        folder = root / name
        groups[name] = sorted(p for p in folder.iterdir()
                              if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS)
    return groups


def inspect(groups):
    records, broken, duplicates = [], [], []
    by_md5 = {}
    for name, paths in groups.items():
        for path in paths:
            try:
                rgb = load_rgb(path)
            except Exception as exc:
                broken.append((name, path, str(exc)))
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            first = by_md5.get(digest)
            if first is not None:
                if first["class_name"] != name:
                    raise ValueError(f"Cross-class exact duplicate needs manual review: {first['path']} vs {path}")
                duplicates.append((name, path, first["path"]))
                continue
            record = dict(path=path, class_name=name, md5=digest, phash=imagehash.phash(rgb),
                          phash_mirror=imagehash.phash(ImageOps.mirror(rgb)))
            by_md5[digest] = record
            records.append(record)
    return records, broken, duplicates


def pair_distance(first, second):
    # 原方向与水平镜像各比一次，取最小汉明距离，镜像重复不再漏检
    return min(first["phash"] - second["phash"], first["phash"] - second["phash_mirror"],
               first["phash_mirror"] - second["phash"], first["phash_mirror"] - second["phash_mirror"])


def near_duplicate_units(records, threshold, mirror_pairs=None):
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    conflicts = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if pair_distance(records[i], records[j]) <= threshold:
                if mirror_pairs is not None and records[i]["phash"] - records[j]["phash"] > threshold:
                    mirror_pairs.append((records[i]["path"], records[j]["path"]))
                if records[i]["class_name"] != records[j]["class_name"]:
                    conflicts.append((records[i]["path"], records[j]["path"]))
                else:
                    parent[find(i)] = find(j)
    if conflicts:
        pairs = ", ".join(f"{a} vs {b}" for a, b in conflicts)
        raise ValueError(f"Cross-class similar images need manual review: {pairs}")

    grouped = defaultdict(list)
    for i, record in enumerate(records):
        grouped[find(i)].append(record)
    return list(grouped.values())


def split_quotas(n):
    val = int(n * SPLIT_RATIOS[1] + 0.5)
    test = int(n * SPLIT_RATIOS[2] + 0.5)
    return {"train": n - val - test, "val": val, "test": test}


def assign(units, quotas, rng):
    shuffled = sorted(units, key=lambda unit: min(r["path"].name for r in unit))
    rng.shuffle(shuffled)
    remaining = dict(quotas)
    assigned = {split: [] for split in SPLITS}
    for unit in shuffled:
        fits = [split for split in SPLITS if remaining[split] >= len(unit)]
        if not fits:
            raise ValueError(f"Burst group of {len(unit)} images does not fit remaining quotas {remaining}")
        target = max(fits, key=lambda split: remaining[split])
        remaining[target] -= len(unit)
        assigned[target].extend(unit)
    if any(remaining.values()):
        raise ValueError(f"Could not fill quotas, remaining {remaining}")
    return assigned


def build_stats(groups, records, broken, duplicates, units_by_class, splits_per_class):
    broken_count = Counter(name for name, _, _ in broken)
    duplicate_count = Counter(name for name, _, _ in duplicates)
    valid_count = Counter(r["class_name"] for r in records)
    stats = []
    for name in sorted(CLASS_CN):
        assigned = splits_per_class.get(name, {split: [] for split in SPLITS})
        near_groups = [unit for unit in units_by_class.get(name, []) if len(unit) > 1]
        row = dict(
            class_name=name, class_cn=CLASS_CN[name], raw=len(groups[name]),
            broken=broken_count[name], exact_duplicate=duplicate_count[name],
            near_group=len(near_groups), near_image=sum(len(unit) for unit in near_groups),
            valid=valid_count[name], train=len(assigned["train"]), val=len(assigned["val"]),
            test=len(assigned["test"]),
        )
        row["total"] = row["train"] + row["val"] + row["test"]
        stats.append(row)
    return stats


def format_stats(stats):
    keys = ("raw", "broken", "exact_duplicate", "near_group", "near_image", "valid", "train", "val", "test", "total")
    header = f"{'class_name':<16}" + "".join(f"{key:>16}" for key in keys)
    lines = [header]
    totals = Counter()
    for row in stats:
        for key in keys:
            totals[key] += row[key]
        lines.append(f"{row['class_name']:<16}" + "".join(f"{row[key]:>16}" for key in keys))
    lines.append(f"{'TOTAL':<16}" + "".join(f"{totals[key]:>16}" for key in keys))
    return "\n".join(lines)


def write_dataset(splits_per_class, output):
    output.mkdir(parents=True)
    rows = []
    for name, assigned in splits_per_class.items():
        stems = [r["path"].stem for records in assigned.values() for r in records]
        if len(stems) != len(set(stems)):
            raise ValueError(f"Conflicting file stems in {name}")
        for split in SPLITS:
            for record in sorted(assigned[split], key=lambda r: r["path"].name):
                folder = output / split / name
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f"{record['path'].stem}.jpg"
                load_rgb(record["path"]).save(target, "JPEG", quality=95)
                rows.append(dict(filepath=target.relative_to(output).as_posix(), class_name=name,
                                 class_cn=CLASS_CN[name], split=split))
    rows.sort(key=lambda row: (SPLITS.index(row["split"]), row["class_name"], row["filepath"]))
    with (output / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def prepare(input_dir, output, threshold=PHASH_THRESHOLD, min_per_class=MIN_PER_CLASS, seed=SEED, verbose=True):
    input_dir, output = Path(input_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists, refusing to overwrite: {output}")
    if output.resolve() == input_dir.resolve() or input_dir.resolve() in output.resolve().parents:
        raise ValueError("Output must be outside the input folder to keep raw images untouched")
    groups = collect(input_dir)
    records, broken, duplicates = inspect(groups)
    units_by_class = defaultdict(list)
    mirror_pairs = []
    for unit in near_duplicate_units(records, threshold, mirror_pairs):
        units_by_class[unit[0]["class_name"]].append(unit)

    if verbose:
        for name, path, reason in broken:
            print(f"broken: {path} ({reason})")
        for _, path, kept in duplicates:
            print(f"exact duplicate removed: {path} == {kept}")
        for first, second in mirror_pairs:
            print(f"mirror similar, manual review: {first} vs {second}")
        for name in sorted(units_by_class):
            for unit in units_by_class[name]:
                if len(unit) > 1:
                    names = sorted(r["path"].name for r in unit)
                    print(f"similar group kept together ({name}): {', '.join(names)}")

    valid_count = Counter(r["class_name"] for r in records)
    gaps = {name: min_per_class - valid_count.get(name, 0) for name in sorted(CLASS_CN)
            if valid_count.get(name, 0) < min_per_class}
    if gaps:
        if verbose:
            print(format_stats(build_stats(groups, records, broken, duplicates, units_by_class, {})))
        detail = ", ".join(f"{name} missing {gap}" for name, gap in gaps.items())
        raise ValueError(f"Not enough valid unique images: {detail}")

    rng = random.Random(seed)
    splits_per_class = {}
    for name in sorted(CLASS_CN):
        units = units_by_class[name]
        quotas = split_quotas(sum(len(unit) for unit in units))
        splits_per_class[name] = assign(units, quotas, rng)

    rows = write_dataset(splits_per_class, output)
    stats = build_stats(groups, records, broken, duplicates, units_by_class, splits_per_class)
    with (output / "stats.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=STATS_FIELDS)
        writer.writeheader()
        writer.writerows(stats)
    if verbose:
        print(format_stats(stats))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Check, deduplicate and split labeled ship images")
    parser.add_argument("--input", type=Path, default=Path("data/raw_labeled_ships"))
    parser.add_argument("--output", type=Path, default=Path("data/sample"))
    parser.add_argument("--phash-threshold", type=int, default=PHASH_THRESHOLD)
    parser.add_argument("--min-per-class", type=int, default=MIN_PER_CLASS)
    args = parser.parse_args()
    prepare(args.input, args.output, args.phash_threshold, args.min_per_class)


if __name__ == "__main__":
    main()