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
    groups = {}
    for name in CLASS_CN:
        folder = root / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise ValueError(f"No images found in {folder}")
        groups[name] = paths
    return groups


def inspect(groups):
    records, broken, duplicates = [], [], []
    by_md5 = {}
    for name in sorted(groups):
        for path in groups[name]:
            try:
                rgb = load_rgb(path)
            except Exception as exc:
                broken.append((path, str(exc)))
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            first = by_md5.get(digest)
            if first is not None:
                if first["class_name"] != name:
                    raise ValueError(f"Cross-class exact duplicate needs manual review: {first['path']} vs {path}")
                duplicates.append((path, first["path"]))
                continue
            record = dict(path=path, class_name=name, md5=digest, phash=imagehash.phash(rgb))
            by_md5[digest] = record
            records.append(record)
    return records, broken, duplicates


def near_duplicate_units(records, threshold):
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    conflicts = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i]["phash"] - records[j]["phash"] <= threshold:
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


def write_dataset(splits_per_class, output):
    if output.exists():
        raise FileExistsError(f"Output already exists, refusing to overwrite: {output}")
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
    if output.exists():
        raise FileExistsError(f"Output already exists, refusing to overwrite: {output}")
    groups = collect(input_dir)
    records, broken, duplicates = inspect(groups)
    counts = Counter(r["class_name"] for r in records)
    gaps = {name: min_per_class - counts.get(name, 0) for name in sorted(CLASS_CN)
            if counts.get(name, 0) < min_per_class}
    if gaps:
        detail = ", ".join(f"{name} missing {gap}" for name, gap in gaps.items())
        raise ValueError(f"Not enough valid unique images: {detail}")

    units_by_class = defaultdict(list)
    for unit in near_duplicate_units(records, threshold):
        units_by_class[unit[0]["class_name"]].append(unit)

    rng = random.Random(seed)
    splits_per_class = {}
    for name in sorted(CLASS_CN):
        units = units_by_class[name]
        quotas = split_quotas(sum(len(unit) for unit in units))
        splits_per_class[name] = assign(units, quotas, rng)

    rows = write_dataset(splits_per_class, output)
    if verbose:
        for path, reason in broken:
            print(f"broken: {path} ({reason})")
        for path, kept in duplicates:
            print(f"exact duplicate removed: {path} == {kept}")
        for name in sorted(splits_per_class):
            assigned = splits_per_class[name]
            bursts = [sorted(r["path"].name for r in unit) for unit in units_by_class[name] if len(unit) > 1]
            for burst in bursts:
                print(f"similar group kept together ({name}): {', '.join(burst)}")
        print(f"{'class_name':<16}{'class_cn':<8}{'train':>6}{'val':>5}{'test':>5}{'total':>7}")
        totals = Counter()
        for name in sorted(splits_per_class):
            assigned = splits_per_class[name]
            counts = {split: len(assigned[split]) for split in SPLITS}
            for split in SPLITS:
                totals[split] += counts[split]
            print(f"{name:<16}{CLASS_CN[name]:<8}{counts['train']:>6}{counts['val']:>5}{counts['test']:>5}"
                  f"{sum(counts.values()):>7}")
        print(f"{'TOTAL':<24}{totals['train']:>6}{totals['val']:>5}{totals['test']:>5}{sum(totals.values()):>7}")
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