"""Color prompts and semantic-label fusion."""

import numpy as np
from PIL import Image

FOREGROUND = ("red", "blue", "yellow", "green")
PALETTE = {
    "black": (0, 0, 0),
    "red": (255, 0, 0),
    "blue": (0, 0, 255),
    "green": (0, 255, 0),
    "yellow": (255, 255, 0),
}


def color_prompt(names, colors):
    clauses = [f"Color the {name} {color}." for name, color in zip(names, colors, strict=True)]
    return " ".join(["Generate a segmentation visualization image.", *clauses, "Color everything else black."])


def batches_of_classes(class_ids):
    return [class_ids[start:start + len(FOREGROUND)] for start in range(0, len(class_ids), len(FOREGROUND))]


def fuse(rgb_masks, requests, num_classes):
    """Choose each request's nearest color, then select the valid claim with minimum L1 error."""
    if not rgb_masks or len(rgb_masks) != len(requests):
        raise ValueError("Provide one RGB mask per request")
    names = list(PALETTE)
    anchors = np.asarray(list(PALETTE.values()), dtype=np.int16)
    normalized = anchors.astype(np.float32) / 255.0
    shape = np.asarray(rgb_masks[0]).shape[:2]
    result = np.full(shape, num_classes, dtype=np.uint16)
    best = np.full(shape, 766, dtype=np.int16)
    for rgb, request in zip(rgb_masks, requests, strict=True):
        pixels = np.asarray(rgb, dtype=np.uint8)
        if pixels.shape != (*shape, 3):
            raise ValueError("Every request mask must have the same RGB dimensions")
        distance = (pixels.astype(np.float32) / 255.0)[..., None, :] - normalized
        closest = (distance ** 2).sum(axis=-1).argmin(axis=-1)
        signed = pixels.astype(np.int16)
        for label, name in zip(request, FOREGROUND):
            anchor = names.index(name)
            claim = closest == anchor
            error = np.abs(signed - anchors[anchor]).sum(axis=-1)
            better = claim & ((error < best) | ((error == best) & (label < result)))
            result[better] = label
            best[better] = error[better]
    return result


def resize_labels(labels, size):
    image = Image.fromarray(np.asarray(labels, dtype=np.int32))
    return np.asarray(image.resize(size, Image.Resampling.NEAREST), dtype=np.uint16)


def save_labels(path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    Image.fromarray(np.asarray(labels, dtype=np.uint16)).save(temporary)
    temporary.replace(path)
