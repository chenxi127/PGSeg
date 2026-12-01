"""Resolve standard dataset layouts into portable JSONL manifests."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .specs import DATASETS, categories


def require_directory(*choices):
    for candidate in choices:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Expected dataset directory: " + " or ".join(map(str, choices)))


def image_captions(path):
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    names = {row["id"]: Path(row["file_name"]).stem for row in payload["images"]}
    result = {}
    for row in payload["annotations"]:
        result.setdefault(names[row["image_id"]], row["caption"])
    return result


def locate(dataset, root, split):
    if dataset.startswith("coco"):
        year = split + "2017"
        folder = root / "coco"
        images = require_directory(folder / year, folder / "images" / year)
        masks = require_directory(folder / "stuffthingmaps" / year, folder / "annotations" / year)
        caption_file = folder / "annotations" / f"captions_{year}.json"
        if not caption_file.is_file():
            raise FileNotFoundError(caption_file)
        captions = image_captions(caption_file)
        return [(p, masks / (p.stem + ".png"), captions.get(p.stem, "")) for p in sorted(images.glob("*.jpg"))]
    if dataset == "ade150":
        subset = "training" if split == "train" else "validation"
        folder = require_directory(root / "ade" / "ADEChallengeData2016", root / "ADEChallengeData2016")
        images = require_directory(folder / "images" / subset)
        masks = require_directory(folder / "annotations" / subset)
        return [(p, masks / (p.stem + ".png"), "") for p in sorted(images.glob("*.jpg"))]
    if dataset == "ade847":
        folder = require_directory(root / "ade" / "ADE20K_2021_17_01", root / "ADE20K_2021_17_01")
        images = require_directory(folder / "images_detectron2" / "validation")
        masks = require_directory(folder / "annotations_detectron2" / "validation")
        return [(p, masks / (p.stem + ".tif"), "") for p in sorted(images.glob("*.jpg"))]
    if dataset.startswith("pc"):
        folder = require_directory(root / "pascal_ctx_d2")
        images = require_directory(folder / "images" / "validation")
        masks = require_directory(folder / f"annotations_ctx{dataset[2:]}" / "validation")
        suffix = ".png" if dataset == "pc59" else ".tif"
        return [(p, masks / (p.stem + suffix), "") for p in sorted(images.glob("*.jpg"))]
    folder = root / "cityscapes"
    images = require_directory(folder / "leftImg8bit" / "val")
    masks = require_directory(folder / "gtFine" / "val")
    return [(p, masks / p.parent.name / p.name.replace("_leftImg8bit", "_gtFine_labelIds"), "")
            for p in sorted(images.glob("*/*_leftImg8bit.png"))]


def label_lookup(dataset):
    spec = DATASETS[dataset]
    default = 0 if dataset == "coco81" else spec.ignore
    records = categories(dataset)
    table = np.full(1 << 16, default, dtype=np.uint16)
    for index, value in enumerate(records):
        if "raw_id" in value:
            table[value["raw_id"]] = index
    return table


def read_labels(path, lookup):
    with Image.open(path) as mask:
        raw = np.asarray(mask)
    if raw.ndim != 2 or raw.dtype.kind not in "ui" or np.any(raw < 0) or np.any(raw >= len(lookup)):
        raise ValueError(f"Expected a single-channel integer label map: {path}")
    return lookup[raw]


def prepare(dataset, root, split, output):
    spec = DATASETS[dataset]
    expected = spec.training_images if split == "train" else spec.validation_images
    if not expected:
        raise ValueError(f"{dataset} does not have a PGSeg training configuration")
    files = locate(dataset, root, split)
    if len(files) != expected:
        raise ValueError(f"{dataset}/{split}: expected {expected} images, found {len(files)}")
    lookup = label_lookup(dataset)
    ids = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as destination:
        try:
            for image_path, label_path, caption in files:
                image_id = image_path.stem
                if image_id in ids:
                    raise ValueError(f"Duplicate image ID: {image_id}")
                ids.add(image_id)
                with Image.open(image_path) as image:
                    width, height = image.size
                labels = read_labels(label_path, lookup)
                if labels.shape != (height, width):
                    raise ValueError(f"Image/label size mismatch: {image_id}")
                row = {
                    "image_id": image_id, "dataset": dataset, "split": split,
                    "image": image_path.relative_to(root).as_posix(),
                    "label": label_path.relative_to(root).as_posix(),
                    "width": width, "height": height, "caption": caption,
                }
                if split == "train":
                    row["class_ids"] = [int(k) for k in np.unique(labels) if k != spec.ignore]
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
        except BaseException:
            temporary.unlink()
            raise
    temporary.replace(output)


def read_manifest(path, dataset, split):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows or any(row["dataset"] != dataset or row["split"] != split for row in rows):
        raise ValueError(f"Expected a nonempty {dataset}/{split} manifest")
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)) or any(not item or Path(item).name != item or item in {".", ".."} for item in ids):
        raise ValueError("Image IDs must be unique file stems")
    return rows
