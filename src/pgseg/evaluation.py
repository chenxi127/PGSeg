"""Evaluate integer semantic masks at the dataset's original resolution."""

import numpy as np
from PIL import Image

from .data import label_lookup, read_labels
from .specs import DATASETS, categories


def score(dataset, rows, data_root, predictions):
    spec = DATASETS[dataset]
    count = len(categories(dataset))
    lookup = label_lookup(dataset)
    matrix = np.zeros((count, count + 1), dtype=np.int64)
    for row in rows:
        truth = read_labels(data_root / row["label"], lookup)
        path = predictions / (row["image_id"] + ".png")
        with Image.open(path) as image:
            predicted = np.asarray(image)
        if predicted.shape != truth.shape or predicted.dtype.kind not in "ui":
            raise ValueError(f"Expected a native-size integer prediction: {path}")
        if (predicted < 0).any() or (predicted > count).any():
            raise ValueError(f"Invalid prediction label: {path}")
        if dataset == "coco81":
            predicted = np.where(predicted == count, 0, predicted)
        valid = truth != spec.ignore
        index = truth[valid].astype(np.int64) * (count + 1) + predicted[valid]
        matrix += np.bincount(index, minlength=matrix.size).reshape(matrix.shape)
    tp = matrix[:, :count].diagonal()
    union = matrix.sum(1) + matrix[:, :count].sum(0) - tp
    active = union > 0
    if not active.any():
        raise ValueError("No valid ground-truth pixels in the supplied evaluation set")
    return {
        "dataset": dataset, "images": len(rows), "valid_pixels": int(matrix.sum()),
        "miou": float(100 * np.mean(tp[active] / union[active])),
        "pixel_accuracy": float(100 * tp.sum() / matrix.sum()),
        "per_class_iou": [float(100 * a / b) if b else None for a, b in zip(tp, union, strict=True)],
    }
