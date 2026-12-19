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
# 待复核清单：数据组按行核对，冲突类型取值见下方四个常量
REVIEW_FIELDS = ("编号", "文件名A", "类别A", "文件名B", "类别B", "冲突类型",
                 "pHash距离", "镜像pHash距离", "处理建议")
REVIEW_EXACT_CROSS = "跨类别完全重复"
REVIEW_CROSS_SIMILAR = "跨类别 pHash/镜像近似"
REVIEW_SAME_GROUP = "同类近似组"
REVIEW_MIRROR_GROUP = "镜像疑似组"
REVIEW_ORDER = (REVIEW_EXACT_CROSS, REVIEW_CROSS_SIMILAR, REVIEW_SAME_GROUP, REVIEW_MIRROR_GROUP)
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
    """读图 → 转 RGB → 算 MD5 / pHash / 镜像 pHash。

    返回 (records, broken, duplicates, cross_exact)：
    - records：参与划分的记录；同类完全重复只留第一张，其余记入 duplicates 并剔除；
    - cross_exact：跨类别完全重复的对，不删除、不改标签，双方都保留在 records 里，仅登记待复核。
    """
    records, broken = [], []
    by_md5 = defaultdict(list)
    for name, paths in groups.items():
        for path in paths:
            try:
                rgb = load_rgb(path)
            except Exception as exc:
                broken.append((name, path, str(exc)))
                continue
            record = dict(path=path, class_name=name, md5=hashlib.md5(path.read_bytes()).hexdigest(),
                          phash=imagehash.phash(rgb), phash_mirror=imagehash.phash(ImageOps.mirror(rgb)))
            by_md5[record["md5"]].append(record)
            records.append(record)

    duplicates, cross_exact, dropped = [], [], set()
    for group in by_md5.values():
        if len(group) < 2:
            continue
        if len({r["class_name"] for r in group}) == 1:
            kept = group[0]
            for record in group[1:]:
                duplicates.append((record["class_name"], record["path"], kept["path"]))
                dropped.add(record["path"])
        else:
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if group[i]["class_name"] != group[j]["class_name"]:
                        cross_exact.append((group[i], group[j]))
    records = [r for r in records if r["path"] not in dropped]
    return records, broken, duplicates, cross_exact


def compare_pair(first, second):
    """返回 (原方向 pHash 距离, 原方向/水平镜像两两比较的最小距离)。"""
    direct = first["phash"] - second["phash"]
    mirror = min(first["phash"] - second["phash_mirror"], first["phash_mirror"] - second["phash"],
                 first["phash_mirror"] - second["phash_mirror"])
    return direct, mirror


def pair_distance(first, second):
    # 原方向与水平镜像各比一次，取最小汉明距离，镜像重复不再漏检
    return min(compare_pair(first, second))


def near_duplicate_units(records, threshold, mirror_pairs=None, cross_pairs=None):
    """同类 pHash/镜像近似用并查集合并成组（整组不拆）；跨类别近似只登记，不合并、不报错。

    mirror_pairs 收集“原方向距离 > 阈值、镜像距离 <= 阈值”的镜像疑似对；
    cross_pairs 收集跨类别近似对（含跨类别镜像近似），交给待复核清单和分组约束使用。
    """
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            direct, mirror = compare_pair(records[i], records[j])
            if min(direct, mirror) > threshold:
                continue
            if mirror_pairs is not None and direct > threshold:
                mirror_pairs.append((records[i]["path"], records[j]["path"]))
            if records[i]["class_name"] != records[j]["class_name"]:
                if cross_pairs is not None:
                    cross_pairs.append((records[i], records[j]))
            else:
                parent[find(i)] = find(j)

    grouped = defaultdict(list)
    for i, record in enumerate(records):
        grouped[find(i)].append(record)
    return list(grouped.values())


def cluster_units(units, links):
    """把同类近似组按跨类别关联合并成簇：同一簇里的图片必须放进同一个 split，避免疑似错标对跨集合泄漏。"""
    unit_of = {}
    for index, unit in enumerate(units):
        for record in unit:
            unit_of[id(record)] = index
    parent = list(range(len(units)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for first, second in links:
        a, b = unit_of.get(id(first)), unit_of.get(id(second))
        if a is not None and b is not None:
            parent[find(a)] = find(b)
    clusters = defaultdict(list)
    for index, unit in enumerate(units):
        clusters[find(index)].extend(unit)
    return list(clusters.values())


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


def build_review(cross_exact, cross_pairs, units, threshold):
    """生成待复核清单行：跨类别完全重复 / 跨类别 pHash·镜像近似 / 同类近似组 / 镜像疑似组。"""
    entries = []
    exact_keys = set()
    for first, second in cross_exact:
        exact_keys.add(frozenset((id(first), id(second))))
        direct, mirror = compare_pair(first, second)
        entries.append(dict(conflict=REVIEW_EXACT_CROSS, first=first, second=second,
                            direct=direct, mirror=mirror,
                            note="MD5 完全相同但类别不同；未删除、未改标签，请数据组确认归属类别"))
    for first, second in cross_pairs:
        if frozenset((id(first), id(second))) in exact_keys:
            continue  # 跨类别完全重复已单独登记，不重复列出
        direct, mirror = compare_pair(first, second)
        hint = "疑似水平镜像，" if direct > threshold else ""
        entries.append(dict(conflict=REVIEW_CROSS_SIMILAR, first=first, second=second,
                            direct=direct, mirror=mirror,
                            note=f"{hint}跨类别 pHash 近似；未删除、未改标签，候选划分中暂按原类别保留并放在同一 split，请数据组确认是否重复或错标"))
    for unit in units:
        if len(unit) < 2:
            continue
        members = sorted(r["path"].name for r in unit)
        for i in range(len(unit)):
            for j in range(i + 1, len(unit)):
                direct, mirror = compare_pair(unit[i], unit[j])
                if min(direct, mirror) > threshold:
                    continue
                if direct > threshold:
                    conflict, hint = REVIEW_MIRROR_GROUP, "疑似水平镜像；"
                else:
                    conflict, hint = REVIEW_SAME_GROUP, ""
                entries.append(dict(conflict=conflict, first=unit[i], second=unit[j], direct=direct,
                                    mirror=mirror,
                                    note=f"{hint}同组共{len(members)}张（{'、'.join(members)}），已整组放入同一 split，请数据组复核是否为连拍/重复/镜像"))

    def order(entry):
        names = sorted((entry["first"]["path"].name, entry["second"]["path"].name))
        return (REVIEW_ORDER.index(entry["conflict"]), names[0], names[1])

    rows = []
    for index, entry in enumerate(sorted(entries, key=order), start=1):
        first, second = entry["first"], entry["second"]
        if first["path"].name > second["path"].name:
            first, second = second, first
        rows.append({
            "编号": f"R{index:03d}",
            "文件名A": first["path"].name,
            "类别A": CLASS_CN[first["class_name"]],
            "文件名B": second["path"].name,
            "类别B": CLASS_CN[second["class_name"]],
            "冲突类型": entry["conflict"],
            "pHash距离": entry["direct"],
            "镜像pHash距离": entry["mirror"],
            "处理建议": entry["note"],
        })
    return rows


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


def check_acceptance(stats, min_per_class=MIN_PER_CLASS, max_per_class=None, min_total=None,
                     max_total=None, min_splits=None):
    """按正式集标准检查统计结果，返回问题列表（空列表表示通过）。"""
    problems = []
    for row in stats:
        valid = row["valid"]
        if valid < min_per_class:
            problems.append(f"{row['class_name']} shortage {min_per_class - valid} "
                            f"(valid {valid}, need >= {min_per_class})")
        if max_per_class is not None and valid > max_per_class:
            problems.append(f"{row['class_name']} excess {valid - max_per_class} "
                            f"(valid {valid}, need <= {max_per_class})")
    total = sum(row["valid"] for row in stats)
    if min_total is not None and total < min_total:
        problems.append(f"total shortage {min_total - total} (valid {total}, need >= {min_total})")
    if max_total is not None and total > max_total:
        problems.append(f"total excess {total - max_total} (valid {total}, need <= {max_total})")
    for split, need in (min_splits or {}).items():
        got = sum(row[split] for row in stats)
        if got < need:
            problems.append(f"{split} split shortage {need - got} (got {got}, need >= {need})")
    return problems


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


def write_review(review_rows, output):
    # 用 utf-8-sig 带 BOM，数据组在 Windows Excel 里直接双击打开不乱码
    with (Path(output) / "review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(review_rows)


def prepare(input_dir, output, threshold=PHASH_THRESHOLD, min_per_class=MIN_PER_CLASS,
            seed=SEED, verbose=True, max_per_class=None, min_total=None, max_total=None,
            min_splits=None):
    input_dir, output = Path(input_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists, refusing to overwrite: {output}")
    if output.resolve() == input_dir.resolve() or input_dir.resolve() in output.resolve().parents:
        raise ValueError("Output must be outside the input folder to keep raw images untouched")
    groups = collect(input_dir)
    records, broken, duplicates, cross_exact = inspect(groups)
    mirror_pairs, cross_pairs = [], []
    units = near_duplicate_units(records, threshold, mirror_pairs, cross_pairs)
    units_by_class = defaultdict(list)
    for unit in units:
        units_by_class[unit[0]["class_name"]].append(unit)
    review_rows = build_review(cross_exact, cross_pairs, units, threshold)

    if verbose:
        for name, path, reason in broken:
            print(f"broken: {path} ({reason})")
        for _, path, kept in duplicates:
            print(f"exact duplicate removed: {path} == {kept}")
        for row in review_rows:
            print(f"review {row['编号']} [{row['冲突类型']}] {row['文件名A']} vs {row['文件名B']}")
        for name in sorted(units_by_class):
            for unit in units_by_class[name]:
                if len(unit) > 1:
                    names = sorted(r["path"].name for r in unit)
                    print(f"similar group kept together ({name}): {', '.join(names)}")

    valid_count = Counter(r["class_name"] for r in records)
    quotas = {name: split_quotas(valid_count.get(name, 0)) for name in sorted(CLASS_CN)}
    remaining = {name: dict(quotas[name]) for name in sorted(CLASS_CN)}
    assigned = {name: {split: [] for split in SPLITS} for name in sorted(CLASS_CN)}
    rng = random.Random(seed)

    # 跨类别关联簇（疑似重复/错标，待数据组确认）先整体分配到同一个 split，其余同类近似组按类配额分配
    clusters = cluster_units(units, cross_pairs + cross_exact)
    mixed = sorted((c for c in clusters if len({r["class_name"] for r in c}) > 1),
                   key=lambda c: min(r["path"].name for r in c))
    rng.shuffle(mixed)
    mixed_records = set()
    for cluster in mixed:
        weights = Counter(r["class_name"] for r in cluster)
        fits = [split for split in SPLITS
                if all(weights[name] <= remaining[name][split] for name in weights)]
        if not fits:
            raise ValueError(f"Cross-class review group of {len(cluster)} images does not fit remaining quotas")
        target = max(fits, key=lambda split: min(remaining[name][split] / quotas[name][split]
                                                 for name in weights))
        for name, count in weights.items():
            remaining[name][target] -= count
        for record in cluster:
            assigned[record["class_name"]][target].append(record)
            mixed_records.add(id(record))

    for name in sorted(CLASS_CN):
        rest = [unit for unit in units_by_class[name] if not any(id(r) in mixed_records for r in unit)]
        part = assign(rest, remaining[name], rng)
        for split in SPLITS:
            assigned[name][split].extend(part[split])

    stats = build_stats(groups, records, broken, duplicates, units_by_class, assigned)
    problems = check_acceptance(stats, min_per_class, max_per_class, min_total, max_total, min_splits)
    if problems:
        if verbose:
            print(format_stats(stats))
        raise ValueError("Acceptance check failed: " + "; ".join(problems))

    rows = write_dataset(assigned, output)
    write_review(review_rows, output)
    with (output / "stats.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=STATS_FIELDS)
        writer.writeheader()
        writer.writerows(stats)
    if verbose:
        print(format_stats(stats))
        print(f"review items: {len(review_rows)} -> {output / 'review.csv'}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Check, deduplicate and split labeled ship images")
    parser.add_argument("--input", type=Path, default=Path("data/raw_labeled_ships"))
    parser.add_argument("--output", type=Path, default=Path("data/sample"))
    parser.add_argument("--phash-threshold", type=int, default=PHASH_THRESHOLD)
    parser.add_argument("--min-per-class", type=int, default=MIN_PER_CLASS)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--min-total", type=int, default=None)
    parser.add_argument("--max-total", type=int, default=None)
    parser.add_argument("--min-train", type=int, default=None)
    parser.add_argument("--min-val", type=int, default=None)
    parser.add_argument("--min-test", type=int, default=None)
    args = parser.parse_args()
    min_splits = {split: value for split, value in
                  zip(SPLITS, (args.min_train, args.min_val, args.min_test)) if value is not None}
    prepare(args.input, args.output, args.phash_threshold, args.min_per_class,
            max_per_class=args.max_per_class, min_total=args.min_total,
            max_total=args.max_total, min_splits=min_splits)


if __name__ == "__main__":
    main()