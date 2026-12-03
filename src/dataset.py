from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from PIL import Image

from .perception.taxonomy import UNIFIED_CLASSES, resolve_class_name

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


@dataclass(slots=True)
class LabeledSample:
    image_path: Path
    labels: list[tuple[str, list[float]]]
    source: str = ""
    split: str | None = None


def coco_xywh_to_yolo(bbox: Sequence[float], width: int, height: int) -> list[float] | None:
    x, y, w, h = (float(value) for value in bbox)
    if width <= 0 or height <= 0 or not np.all(np.isfinite([x, y, w, h])) or w <= 0 or h <= 0:
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [
        (x1 + x2) / 2.0 / width,
        (y1 + y2) / 2.0 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    ]


def _clip01(values: Sequence[float]) -> list[float]:
    return [float(min(1.0, max(0.0, value))) for value in values]


def remap_yolo_line(
    fields: Sequence[str],
    source_names: Sequence[str],
    class_map: dict[str, str | None] | None,
) -> tuple[str, list[float]] | None:
    if len(fields) < 5:
        return None
    class_id = int(float(fields[0]))
    if class_id < 0 or class_id >= len(source_names):
        return None
    name = resolve_class_name(source_names[class_id], class_map)
    if name is None:
        return None
    try:
        coords = [float(value) for value in fields[1:]]
    except ValueError:
        return None
    if not np.all(np.isfinite(coords)):
        return None
    if len(coords) == 4:
        if coords[2] <= 0 or coords[3] <= 0:
            return None
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        if len(coords) // 2 < 3:
            return None
    else:
        return None
    return name, _clip01(coords)


def _names_list(names: Any) -> list[str]:
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda value: int(value))]
    return [str(name) for name in names]


def _read_root_data_yaml(root: Path) -> dict[str, Any]:
    path = root / "data.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def collect_coco_source(
    images_dir: str | Path,
    annotations: str | Path,
    class_map: dict[str, str | None] | None = None,
    source_name: str = "coco",
    verify_images: bool = False,
) -> list[LabeledSample]:
    images_dir = Path(images_dir)
    with Path(annotations).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    categories = {int(item["id"]): str(item["name"]) for item in payload.get("categories", [])}
    images = {int(item["id"]): item for item in payload.get("images", [])}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in payload.get("annotations", []):
        grouped[int(annotation["image_id"])].append(annotation)

    samples: list[LabeledSample] = []
    for image_id, annotations in grouped.items():
        info = images.get(image_id)
        if info is None:
            continue
        image_path = images_dir / str(info["file_name"])
        if not image_path.exists():
            continue
        width, height = int(info.get("width", 0)), int(info.get("height", 0))
        if width <= 0 or height <= 0:
            if verify_images:
                with Image.open(image_path) as handle:
                    width, height = handle.size
            else:
                continue
        labels: list[tuple[str, list[float]]] = []
        for annotation in annotations:
            category = categories.get(int(annotation.get("category_id", -1)))
            if category is None:
                continue
            name = resolve_class_name(category, class_map)
            if name is None:
                continue
            coords = coco_xywh_to_yolo(annotation.get("bbox", []), width, height)
            if coords is not None:
                labels.append((name, coords))
        if labels:
            samples.append(LabeledSample(image_path, labels, source_name))
    return samples


def collect_yolo_source(
    root: str | Path,
    class_map: dict[str, str | None] | None = None,
    source_name: str = "yolo",
    names: Sequence[str] | None = None,
    split: str | None = None,
) -> list[LabeledSample]:
    root = Path(root)
    root_data = _read_root_data_yaml(root)
    source_names = _names_list(names) if names else _names_list(root_data.get("names", []))
    if not source_names:
        raise ValueError(f"no class names found for YOLO source {root}; provide `names` in the config")

    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.exists():
        raise FileNotFoundError(f"images directory not found: {images_dir}")

    samples: list[LabeledSample] = []
    image_paths = sorted(
        path for path in images_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    for image_path in image_paths:
        relative = image_path.relative_to(images_dir)
        label_path = (labels_dir / relative).with_suffix(".txt")
        if not label_path.exists():
            continue
        labels: list[tuple[str, list[float]]] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            remapped = remap_yolo_line(line.split(), source_names, class_map)
            if remapped is not None:
                labels.append(remapped)
        if labels:
            samples.append(LabeledSample(image_path, labels, source_name, split))
    return samples


def load_sources(config: dict[str, Any], verify_images: bool = False) -> list[LabeledSample]:
    samples: list[LabeledSample] = []
    for source in config.get("sources", []) or []:
        source_type = str(source.get("type", "")).lower()
        name = str(source.get("name", source_type or "source"))
        class_map = source.get("class_map") or None
        if source_type == "coco":
            samples.extend(
                collect_coco_source(
                    images_dir=source["images"],
                    annotations=source["annotations"],
                    class_map=class_map,
                    source_name=name,
                    verify_images=verify_images,
                )
            )
        elif source_type == "yolo":
            samples.extend(
                collect_yolo_source(
                    root=source["root"],
                    class_map=class_map,
                    source_name=name,
                    names=source.get("names"),
                    split=source.get("split"),
                )
            )
        else:
            raise ValueError(f"unsupported source type: {source_type!r}")
    return samples


def file_sha1(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Content hash of a file; identical files hash identically regardless of name."""
    digest = hashlib.sha1()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(path: str | Path, size: int = 8) -> int:
    """64-bit dHash (for size=8); robust to re-encoding and mild resizing."""
    with Image.open(path) as handle:
        gray = handle.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _popcount64(values: np.ndarray) -> np.ndarray:
    as_bytes = values.astype(">u8").view(np.uint8).reshape(len(values), 8)
    return np.unpackbits(as_bytes, axis=1).sum(axis=1)


def group_duplicate_indices(
    samples: Sequence[LabeledSample],
    near_threshold: int | None = None,
) -> list[list[int]]:
    """Group sample indices that are the same photo.

    Exact duplicates share a SHA-1 of the file bytes. When ``near_threshold`` is set
    (Hamming distance on a 64-bit dHash, e.g. 4), visually near-identical images are
    merged too. Samples whose file cannot be read stay in a group of their own.
    """
    parent = list(range(len(samples)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    first_by_hash: dict[str, int] = {}
    for index, sample in enumerate(samples):
        try:
            key = file_sha1(sample.image_path)
        except (OSError, TypeError):
            continue
        if key in first_by_hash:
            union(first_by_hash[key], index)
        else:
            first_by_hash[key] = index

    if near_threshold is not None and near_threshold >= 0:
        representatives = sorted(first_by_hash.values())
        hashes: list[int] = []
        usable: list[int] = []
        for index in representatives:
            try:
                hashes.append(difference_hash(samples[index].image_path))
                usable.append(index)
            except (OSError, ValueError):
                continue
        if len(usable) > 1:
            array = np.array(hashes, dtype=np.uint64)
            for position in range(len(usable) - 1):
                distances = _popcount64(array[position + 1 :] ^ array[position])
                for offset in np.nonzero(distances <= near_threshold)[0]:
                    union(usable[position], usable[position + 1 + int(offset)])

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(samples)):
        groups[find(index)].append(index)
    return [groups[root] for root in sorted(groups)]


def merge_group_labels(samples: Sequence[LabeledSample], group: Sequence[int]) -> list[tuple[str, list[float]]]:
    """Union labels from duplicate copies, preserving order and dropping exact repeats."""
    merged: list[tuple[str, list[float]]] = []
    seen: set[tuple[str, tuple[float, ...]]] = set()
    for index in group:
        for name, coords in samples[index].labels:
            key = (name, tuple(round(float(value), 6) for value in coords))
            if key in seen:
                continue
            seen.add(key)
            merged.append((name, list(coords)))
    return merged


def dedupe_samples(
    samples: Sequence[LabeledSample],
    near_threshold: int | None = None,
) -> tuple[list[LabeledSample], dict[str, Any]]:
    """Collapse duplicate photos to one sample and union their labels.

    Different sources can label the same photo differently (for example one source
    may include a window while another only labelled the furniture). Keeping the
    union preserves all annotations instead of discarding one source's work.
    """
    groups = group_duplicate_indices(samples, near_threshold)
    kept: list[LabeledSample] = []
    for group in groups:
        best = max(group, key=lambda index: (len(samples[index].labels), -index))
        labels = merge_group_labels(samples, group)
        kept.append(replace(samples[best], labels=labels))
    report = {
        "input": len(samples),
        "unique": len(kept),
        "removed": len(samples) - len(kept),
        "near_threshold": near_threshold,
    }
    return kept, report


def _label_bbox_area(coords: Sequence[float]) -> float:
    if len(coords) == 4:
        return float(coords[2]) * float(coords[3])
    if len(coords) >= 6 and len(coords) % 2 == 0:
        xs = [float(value) for value in coords[0::2]]
        ys = [float(value) for value in coords[1::2]]
        return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
    return 1.0


def filter_samples(
    samples: Sequence[LabeledSample],
    max_boxes_per_image: int | None = None,
    max_class_instances: dict[str, int] | None = None,
    min_box_area: float | None = None,
    min_boxes_per_image: int | None = None,
    required_any: Sequence[str] | None = None,
) -> tuple[list[LabeledSample], dict[str, Any]]:
    """Drop non-room outliers (facades, pathological label counts) and tiny boxes."""
    class_limits = {str(name): int(limit) for name, limit in (max_class_instances or {}).items()}
    required = {str(name) for name in (required_any or [])}
    kept: list[LabeledSample] = []
    reasons: Counter[str] = Counter()
    examples: list[str] = []
    boxes_before = sum(len(sample.labels) for sample in samples)

    for sample in samples:
        labels = sample.labels
        if min_box_area and min_box_area > 0:
            labels = [
                (name, coords)
                for name, coords in labels
                if _label_bbox_area(coords) >= float(min_box_area)
            ]

        counts = Counter(name for name, _ in labels)
        reason = None
        if not labels:
            reason = "no_labels"
        elif min_boxes_per_image is not None and len(labels) < int(min_boxes_per_image):
            reason = "min_boxes_per_image"
        elif required and not any(counts.get(name, 0) for name in required):
            reason = "required_any"
        elif max_boxes_per_image is not None and len(labels) > int(max_boxes_per_image):
            reason = "max_boxes_per_image"
        else:
            exceeded = sorted(
                name for name, limit in class_limits.items() if counts.get(name, 0) > limit
            )
            if exceeded:
                reason = "max_class_instances:" + ",".join(exceeded)

        if reason is not None:
            reasons[reason] += 1
            if len(examples) < 20:
                examples.append(sample.image_path.name)
            continue

        kept.append(replace(sample, labels=labels) if labels is not sample.labels else sample)

    report = {
        "input": len(samples),
        "kept": len(kept),
        "removed": len(samples) - len(kept),
        "boxes_before": boxes_before,
        "boxes_after": sum(len(sample.labels) for sample in kept),
        "reasons": dict(reasons),
        "examples": examples,
        "max_boxes_per_image": max_boxes_per_image,
        "max_class_instances": class_limits,
        "min_box_area": min_box_area,
        "min_boxes_per_image": min_boxes_per_image,
        "required_any": sorted(required),
    }
    return kept, report


def check_split_leakage(
    splits: dict[str, Sequence[LabeledSample]],
    near_threshold: int | None = None,
) -> dict[str, Any]:
    """Count photos that appear in more than one split (should be zero)."""
    flat: list[LabeledSample] = []
    owner: list[str] = []
    for split in SPLITS:
        for sample in splits.get(split, []):
            flat.append(sample)
            owner.append(split)
    leaking = 0
    pairs: Counter[str] = Counter()
    for group in group_duplicate_indices(flat, near_threshold):
        present = sorted({owner[index] for index in group})
        if len(present) > 1:
            leaking += 1
            pairs["+".join(present)] += 1
    return {"leaking_groups": leaking, "by_split_pair": dict(pairs), "near_threshold": near_threshold}


def split_counts(count: int, ratios: dict[str, float]) -> dict[str, int]:
    if count <= 0:
        return {split: 0 for split in SPLITS}
    train_ratio = float(ratios.get("train", 0.7))
    val_ratio = float(ratios.get("val", 0.15))
    test_ratio = float(ratios.get("test", 0.15))
    total = train_ratio + val_ratio + test_ratio
    if total <= 0:
        raise ValueError("split ratios must sum to a positive value")
    train_ratio, val_ratio, test_ratio = train_ratio / total, val_ratio / total, test_ratio / total
    if count == 1:
        return {"train": 1, "val": 0, "test": 0}
    train_count = max(1, min(count - 1, int(round(count * train_ratio))))
    remaining = count - train_count
    if remaining == 0:
        return {"train": count, "val": 0, "test": 0}
    if remaining == 1:
        return {"train": train_count, "val": 1, "test": 0}
    val_count = max(1, min(remaining - 1, int(round(remaining * val_ratio / (val_ratio + test_ratio)))))
    test_count = remaining - val_count
    return {"train": train_count, "val": val_count, "test": test_count}


def _sample_classes(sample: LabeledSample) -> list[str]:
    return sorted({name for name, _ in sample.labels})


def assign_splits(
    samples: Sequence[LabeledSample],
    ratios: dict[str, float],
    seed: int = 0,
    stratify: bool = True,
) -> dict[str, list[LabeledSample]]:
    """Assign samples to splits, optionally preserving the per-class mix.

    Plain shuffling leaves rare classes (bed, couch) with only a handful of test
    instances. The stratified path iteratively places rare classes first and picks
    the split that most needs the sample's classes while still respecting the exact
    split capacities from :func:`split_counts`.
    """
    ordered = list(samples)
    random.Random(seed).shuffle(ordered)
    counts = split_counts(len(ordered), ratios)
    splits: dict[str, list[LabeledSample]] = {split: [] for split in SPLITS}
    if not stratify or len(ordered) < 3:
        cursor = 0
        for split in SPLITS:
            splits[split] = ordered[cursor : cursor + counts[split]]
            cursor += counts[split]
        return splits

    totals = Counter()
    for sample in ordered:
        totals.update(set(_sample_classes(sample)))
    desired = {
        split: {name: counts[split] * total / len(ordered) for name, total in totals.items()}
        for split in SPLITS
    }
    assigned = {split: Counter() for split in SPLITS}
    remaining = dict(counts)
    ordered.sort(key=lambda sample: (min((totals[name] for name in _sample_classes(sample)), default=len(ordered)), -len(sample.labels)))

    for sample in ordered:
        classes = _sample_classes(sample)
        best_split = None
        best_value = None
        for split in SPLITS:
            if remaining[split] <= 0:
                continue
            class_need = 0.0
            for name in classes:
                target = desired[split].get(name, 0.0)
                if target > 0:
                    class_need += max(0.0, target - assigned[split][name]) / target
            capacity_need = remaining[split] / max(1, counts[split])
            value = class_need + 0.5 * capacity_need
            if best_value is None or value > best_value:
                best_split, best_value = split, value
        if best_split is None:
            best_split = next(split for split in SPLITS if remaining[split] > 0)
        splits[best_split].append(sample)
        remaining[best_split] -= 1
        assigned[best_split].update(classes)
    return splits


def keep_source_splits(samples: Sequence[LabeledSample]) -> dict[str, list[LabeledSample]]:
    splits: dict[str, list[LabeledSample]] = {split: [] for split in SPLITS}
    for sample in samples:
        split = sample.split if sample.split in SPLITS else "train"
        splits[split].append(sample)
    return splits


def _transfer_image(source: Path, destination: Path, copy_mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if copy_mode == "link":
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def _clear_directory(path: Path) -> None:
    if not path.exists():
        return
    for entry in path.iterdir():
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def write_dataset(
    splits: dict[str, list[LabeledSample]],
    output: str | Path,
    class_names: Sequence[str] = UNIFIED_CLASSES,
    copy_mode: str = "copy",
    verify_images: bool = False,
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if copy_mode not in {"copy", "link"}:
        raise ValueError("copy_mode must be 'copy' or 'link'")
    output = Path(output)
    for split in SPLITS:
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        _clear_directory(image_dir)
        _clear_directory(label_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
    for cache in (output / "labels").glob("*.cache"):
        cache.unlink()

    counts: dict[str, dict[str, int]] = {split: Counter() for split in SPLITS}
    index_lookup = {name: index for index, name in enumerate(class_names)}
    index = 0
    written = 0
    skipped = 0

    for split in SPLITS:
        for sample in splits.get(split, []):
            if verify_images:
                try:
                    with Image.open(sample.image_path) as handle:
                        handle.verify()
                except Exception:
                    skipped += 1
                    continue
            digest = hashlib.sha1(str(sample.image_path.resolve()).encode("utf-8")).hexdigest()[:8]
            suffix = sample.image_path.suffix.lower() or ".jpg"
            stem = f"{index:07d}_{digest}"
            index += 1
            destination = output / "images" / split / f"{stem}{suffix}"
            label_destination = output / "labels" / split / f"{stem}.txt"
            _transfer_image(sample.image_path, destination, copy_mode)
            lines = []
            sample_counts: Counter[str] = Counter()
            for name, coords in sample.labels:
                if name not in index_lookup:
                    continue
                lines.append(f"{index_lookup[name]} " + " ".join(f"{value:.6f}" for value in coords))
                sample_counts[name] += 1
            label_destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[split].update(sample_counts)
            written += 1

    manifest = {
        "output": str(output.resolve()),
        "num_images": written,
        "num_skipped": skipped,
        "classes": list(class_names),
        "splits": {split: dict(counts[split]) for split in SPLITS},
    }
    means = [sum(counts[split].values()) for split in SPLITS]
    manifest["instances"] = dict(zip(SPLITS, means))
    if extra_manifest:
        manifest.update(extra_manifest)

    data_yaml = {
        "path": str(output.resolve()),
        "train": f"images/{SPLITS[0]}",
        "val": f"images/{SPLITS[1]}",
        "test": f"images/{SPLITS[2]}",
        "nc": len(class_names),
        "names": list(class_names),
    }
    with (output / "data.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False)
    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest
