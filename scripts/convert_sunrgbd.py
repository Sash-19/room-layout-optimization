from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

CLASS_MAP: dict[str, str] = {
    "bed": "bed",
    "beds": "bed",
    "chair": "chair",
    "chairs": "chair",
    "armchair": "chair",
    "sofa": "couch",
    "sofas": "couch",
    "couch": "couch",
    "couches": "couch",
    "table": "table",
    "tables": "table",
    "diningtable": "table",
    "kitchentable": "table",
    "coffeetable": "table",
    "teatable": "table",
    "cocktailtable": "table",
    "endtable": "table",
    "sidetable": "table",
    "bedsidetable": "table",
    "nighttable": "table",
    "centertable": "table",
    "roundtable": "table",
    "conferencetable": "table",
    "desk": "desk",
    "desks": "desk",
    "computerdesk": "desk",
    "officedesk": "desk",
    "workdesk": "desk",
    "schooldesk": "desk",
    "studydesk": "desk",
    "cabinet": "cabinet",
    "cabinets": "cabinet",
    "cupboard": "cabinet",
    "cupboards": "cabinet",
    "dresser": "cabinet",
    "dressers": "cabinet",
    "chestofdrawers": "cabinet",
    "wardrobe": "cabinet",
    "nightstand": "cabinet",
    "nightstands": "cabinet",
    "shelf": "cabinet",
    "shelfs": "cabinet",
    "shelfes": "cabinet",
    "shelves": "cabinet",
    "bookshelf": "cabinet",
    "bookshelves": "cabinet",
    "filecabinet": "cabinet",
    "filingcabinet": "cabinet",
    "door": "door",
    "doors": "door",
    "window": "window",
    "windows": "window",
}

CLASS_NAMES = ["bed", "desk", "chair", "couch", "table", "cabinet", "door", "window"]
CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert SUN RGB-D 2D polygons to YOLO labels")
    parser.add_argument("--root", default="data/raw/sunrgbd/SUNRGBD")
    parser.add_argument("--output", default="data/raw/sunrgbd_yolo")
    parser.add_argument("--copy-mode", choices=("link", "copy"), default="link")
    parser.add_argument("--min-area", type=float, default=1e-5)
    return parser.parse_args()


def _find_image(scene_dir: Path) -> Path | None:
    image_dir = scene_dir / "image"
    if not image_dir.is_dir():
        return None
    candidates = sorted(image_dir.glob("*.jpg"))
    return candidates[0] if candidates else None


def _object_boxes(annotation: dict[str, Any]) -> list[tuple[str, tuple[float, float, float, float]]]:
    objects = annotation.get("objects", [])
    if not isinstance(objects, list):
        return []
    names = [str(item.get("name", "")).strip().lower() for item in objects if isinstance(item, dict)]

    boxes: dict[int, list[float]] = {}
    for frame in annotation.get("frames", []):
        if not isinstance(frame, dict):
            continue
        for polygon in frame.get("polygon", []):
            if not isinstance(polygon, dict):
                continue
            index = polygon.get("object")
            if not isinstance(index, int) or index < 0 or index >= len(names):
                continue
            xs = polygon.get("x") or []
            ys = polygon.get("y") or []
            if not isinstance(xs, list) or not isinstance(ys, list):
                continue
            if len(xs) < 3 or len(xs) != len(ys):
                continue
            box = boxes.setdefault(index, [float("inf"), float("inf"), float("-inf"), float("-inf")])
            box[0] = min(box[0], min(float(value) for value in xs))
            box[1] = min(box[1], min(float(value) for value in ys))
            box[2] = max(box[2], max(float(value) for value in xs))
            box[3] = max(box[3], max(float(value) for value in ys))

    labeled: list[tuple[str, tuple[float, float, float, float]]] = []
    for index, (x1, y1, x2, y2) in boxes.items():
        name = CLASS_MAP.get(names[index])
        if name is None:
            continue
        labeled.append((name, (x1, y1, x2, y2)))
    return labeled


def _write_image(source: Path, target: Path, copy_mode: str) -> None:
    if target.exists():
        target.unlink()
    if copy_mode == "link":
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def main() -> int:
    args = parse_args()
    root = (ROOT / args.root).resolve()
    output = (ROOT / args.output).resolve()
    images_dir = output / "images"
    labels_dir = output / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    annotations = sorted(root.rglob("annotation2Dfinal/index.json"))
    class_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    skipped = Counter()
    written = 0
    boxes_written = 0
    scenes: list[tuple[str, str]] = []

    for index, annotation_path in enumerate(annotations, start=1):
        try:
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            skipped["json"] += 1
            continue
        if not isinstance(annotation, dict):
            skipped["json"] += 1
            continue

        scene_dir = annotation_path.parent.parent
        image_path = _find_image(scene_dir)
        if image_path is None:
            skipped["image"] += 1
            continue

        try:
            width, height = Image.open(image_path).size
        except OSError:
            skipped["image"] += 1
            continue
        if width <= 0 or height <= 0:
            skipped["image"] += 1
            continue

        labels: list[tuple[int, float, float, float, float]] = []
        image_class_counts: Counter[str] = Counter()
        for name, (x1, y1, x2, y2) in _object_boxes(annotation):
            x1 = min(max(x1, 0.0), float(width))
            x2 = min(max(x2, 0.0), float(width))
            y1 = min(max(y1, 0.0), float(height))
            y2 = min(max(y2, 0.0), float(height))
            box_width = x2 - x1
            box_height = y2 - y1
            if box_width <= 0 or box_height <= 0:
                continue
            if (box_width * box_height) / (width * height) < args.min_area:
                continue
            cx = (x1 + x2) / 2.0 / width
            cy = (y1 + y2) / 2.0 / height
            labels.append((CLASS_INDEX[name], cx, cy, box_width / width, box_height / height))
            image_class_counts[name] += 1

        if not labels:
            skipped["no_labels"] += 1
            continue

        relative = image_path.parent.parent.relative_to(root)
        stem = "_".join(relative.parts)
        target_image = images_dir / f"{stem}{image_path.suffix.lower()}"
        _write_image(image_path, target_image, args.copy_mode)

        with (labels_dir / f"{stem}.txt").open("w", encoding="utf-8") as handle:
            for class_id, cx, cy, box_width, box_height in labels:
                handle.write(
                    f"{class_id} {cx:.6f} {cy:.6f} {box_width:.6f} {box_height:.6f}\n"
                )

        scene_file = scene_dir / "scene.txt"
        scene = scene_file.read_text(encoding="utf-8", errors="ignore").strip() if scene_file.is_file() else ""
        scenes.append((stem, scene))
        scene_counts[scene] += 1
        written += 1
        boxes_written += len(labels)
        class_counts.update(image_class_counts)

        if index % 1000 == 0:
            print(f"Processed {index}/{len(annotations)} annotations ({written} images)")

    with (output / "scenes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "scene"])
        writer.writerows(scenes)

    manifest = {
        "source": str(root),
        "output": str(output),
        "annotations": len(annotations),
        "images": written,
        "boxes": boxes_written,
        "class_counts": dict(sorted(class_counts.items())),
        "scene_counts": dict(sorted(scene_counts.items())),
        "skipped": dict(skipped),
        "class_map": CLASS_MAP,
        "class_names": CLASS_NAMES,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("annotations", "images", "boxes", "class_counts", "skipped")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
