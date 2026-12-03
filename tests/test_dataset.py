import json

import pytest
import yaml
from PIL import Image

from src.dataset import (
    LabeledSample,
    assign_splits,
    check_split_leakage,
    coco_xywh_to_yolo,
    collect_coco_source,
    dedupe_samples,
    difference_hash,
    remap_yolo_line,
    split_counts,
    write_dataset,
)


def test_coco_xywh_to_yolo_and_clipping():
    assert coco_xywh_to_yolo([10, 20, 30, 40], 100, 200) == pytest.approx([0.25, 0.2, 0.3, 0.2])
    assert coco_xywh_to_yolo([90, 190, 30, 40], 100, 200) == pytest.approx([0.95, 0.975, 0.1, 0.05])
    assert coco_xywh_to_yolo([0, 0, 0, 10], 100, 200) is None
    assert coco_xywh_to_yolo([-20, -20, 10, 10], 100, 200) is None


def test_remap_yolo_line_handles_boxes_polygons_and_unknowns():
    names = ["Sofa", "Cupboard", "Car"]
    class_map = {"Sofa": "couch", "Cupboard": "cabinet"}
    assert remap_yolo_line(["0", "0.5", "0.5", "0.2", "0.2"], names, class_map) == (
        "couch",
        [0.5, 0.5, 0.2, 0.2],
    )
    polygon = remap_yolo_line(["1", "0.1", "0.1", "0.4", "0.1", "0.4", "0.4"], names, class_map)
    assert polygon is not None and polygon[0] == "cabinet" and len(polygon[1]) == 6
    assert remap_yolo_line(["2", "0.5", "0.5", "0.2", "0.2"], names, class_map) is None
    assert remap_yolo_line(["0", "0.5", "0.5", "0", "0.2"], names, class_map) is None
    assert remap_yolo_line(["0", "0.5", "0.5"], names, class_map) is None


def test_split_counts_are_deterministic_and_complete():
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    for count in range(1, 25):
        counts = split_counts(count, ratios)
        assert sum(counts.values()) == count
        assert counts["train"] >= 1
    assert split_counts(10, ratios) == {"train": 7, "val": 2, "test": 1}
    assert split_counts(0, ratios) == {"train": 0, "val": 0, "test": 0}


def test_assign_splits_is_seeded():
    samples = [LabeledSample(None, [("bed", [0.5, 0.5, 0.2, 0.2])], "x") for _ in range(12)]
    first = assign_splits(samples, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=3)
    second = assign_splits(samples, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=3)
    assert [len(first[split]) for split in ("train", "val", "test")] == [8, 2, 2]
    assert [id(item) for item in first["train"]] == [id(item) for item in second["train"]]


def test_write_dataset_produces_yolo_structure(tmp_path):
    images = tmp_path / "src"
    images.mkdir()
    for index, color in enumerate([(255, 0, 0), (0, 255, 0)]):
        Image.new("RGB", (20, 10), color).save(images / f"room{index}.jpg")
    samples = {
        "train": [
            LabeledSample(images / "room0.jpg", [("bed", [0.5, 0.5, 0.4, 0.4])], "test"),
            LabeledSample(images / "room1.jpg", [("window", [0.5, 0.5, 0.2, 0.2])], "test"),
        ],
        "val": [],
        "test": [],
    }
    output = tmp_path / "processed"
    manifest = write_dataset(samples, output)

    assert manifest["num_images"] == 2
    assert manifest["instances"] == {"train": 2, "val": 0, "test": 0}
    data_yaml = yaml.safe_load((output / "data.yaml").read_text())
    assert data_yaml["nc"] == 8
    assert data_yaml["names"][0] == "bed"
    assert data_yaml["names"][7] == "window"
    assert len(list((output / "images" / "train").iterdir())) == 2
    label_files = list((output / "labels" / "train").glob("*.txt"))
    assert len(label_files) == 2
    classes = {path.read_text().split()[0] for path in label_files}
    assert classes == {"0", "7"}


def test_collect_coco_source(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (10, 10), (0, 0, 0)).save(images / "a.jpg")
    payload = {
        "categories": [{"id": 1, "name": "sofa"}, {"id": 2, "name": "car"}],
        "images": [{"id": 1, "file_name": "a.jpg", "width": 10, "height": 10}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 4, 4]},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [0, 0, 5, 5]},
        ],
    }
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps(payload))
    samples = collect_coco_source(images, annotations)
    assert len(samples) == 1
    assert samples[0].labels[0][0] == "couch"
    assert samples[0].labels[0][1] == pytest.approx([0.3, 0.3, 0.4, 0.4])


def _noise_image(path, seed, size=(64, 48)):
    import numpy as np

    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype="uint8")).save(path)


def test_dedupe_collapses_files_shared_between_sources(tmp_path):
    root_a, root_b = tmp_path / "a", tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()
    for name, seed in (("x.png", 1), ("y.png", 2), ("z.png", 3)):
        _noise_image(root_a / name, seed)
    for name, seed in (("x.png", 1), ("y.png", 2), ("w.png", 4)):  # x, y duplicated across sources
        _noise_image(root_b / name, seed)
    label = [("bed", [0.5, 0.5, 0.2, 0.2])]
    samples = [LabeledSample(root_a / n, list(label), "a") for n in ("x.png", "y.png", "z.png")]
    samples += [LabeledSample(root_b / n, list(label), "b") for n in ("x.png", "y.png", "w.png")]

    unique, report = dedupe_samples(samples)
    assert report == {"input": 6, "unique": 4, "removed": 2, "near_threshold": None}
    assert len(unique) == 4


def test_dedupe_keeps_best_labelled_copy_and_is_stable(tmp_path):
    first, second = tmp_path / "1.png", tmp_path / "2.png"
    _noise_image(first, 7)
    second.write_bytes(first.read_bytes())
    sparse = LabeledSample(first, [("bed", [0.5, 0.5, 0.2, 0.2])], "a")
    rich = LabeledSample(second, [("bed", [0.5, 0.5, 0.2, 0.2]), ("window", [0.3, 0.3, 0.1, 0.1])], "b")
    unique, _ = dedupe_samples([sparse, rich])
    assert unique == [rich]
    unique_again, _ = dedupe_samples([sparse, rich])
    assert unique_again == unique


def test_dedupe_near_duplicates_only_when_enabled(tmp_path):
    original, reencoded, other = tmp_path / "o.png", tmp_path / "r.jpg", tmp_path / "p.png"
    _noise_image(original, 11, size=(128, 96))
    with Image.open(original) as handle:
        handle.save(reencoded, quality=60)
    _noise_image(other, 99, size=(128, 96))
    label = [("bed", [0.5, 0.5, 0.2, 0.2])]
    samples = [LabeledSample(path, list(label), "s") for path in (original, reencoded, other)]

    assert dedupe_samples(samples)[1]["unique"] == 3  # byte-different, so exact mode keeps all
    near, report = dedupe_samples(samples, near_threshold=10)
    assert report["unique"] == 2
    assert difference_hash(original) != difference_hash(other)


def test_check_split_leakage_flags_shared_photos(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    _noise_image(a, 1)
    b.write_bytes(a.read_bytes())
    label = [("bed", [0.5, 0.5, 0.2, 0.2])]
    leaking = {
        "train": [LabeledSample(a, list(label), "s")],
        "val": [],
        "test": [LabeledSample(b, list(label), "s")],
    }
    result = check_split_leakage(leaking)
    assert result["leaking_groups"] == 1
    assert result["by_split_pair"] == {"test+train": 1}

    unique, _ = dedupe_samples([item for items in leaking.values() for item in items])
    clean = {"train": unique, "val": [], "test": []}
    assert check_split_leakage(clean)["leaking_groups"] == 0


def test_dedupe_tolerates_unreadable_paths():
    samples = [LabeledSample(None, [("bed", [0.5, 0.5, 0.2, 0.2])], "s") for _ in range(3)]
    unique, report = dedupe_samples(samples)
    assert report["unique"] == 3 and len(unique) == 3

def test_dedupe_unions_labels_from_duplicate_sources(tmp_path):
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    _noise_image(first, 21)
    second.write_bytes(first.read_bytes())
    one = LabeledSample(first, [("bed", [0.5, 0.5, 0.2, 0.2])], "a")
    two = LabeledSample(second, [("window", [0.2, 0.2, 0.1, 0.1])], "b")
    unique, report = dedupe_samples([one, two])
    assert report["unique"] == 1
    assert len(unique) == 1
    assert {name for name, _ in unique[0].labels} == {"bed", "window"}


def test_assign_splits_stratifies_rare_classes():
    label = [("window", [0.5, 0.5, 0.2, 0.2])]
    samples = [LabeledSample(None, list(label), "x") for _ in range(140)]
    samples += [LabeledSample(None, [("couch", [0.5, 0.5, 0.2, 0.2])], "x") for _ in range(30)]
    samples += [LabeledSample(None, [("bed", [0.5, 0.5, 0.2, 0.2])], "x") for _ in range(20)]
    splits = assign_splits(samples, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=5)
    assert [len(splits[split]) for split in ("train", "val", "test")] == [133, 28, 29]
    for split in ("train", "val", "test"):
        classes = {name for item in splits[split] for name, _ in item.labels}
        assert {"bed", "couch", "window"} <= classes
