"""Dataset and classifier settings shared by the command-line entry points."""

from dataclasses import dataclass
from importlib.resources import files
import json


@dataclass(frozen=True)
class DatasetSpec:
    validation_images: int
    classifier: str
    training_images: int = 0
    ignore: int = 255
    captions: bool = False


DATASETS = {
    "coco81": DatasetSpec(5000, "01.pt", captions=True),
    "coco171": DatasetSpec(5000, "01.pt", 118287, captions=True),
    "ade150": DatasetSpec(2000, "02.pt", 20210),
    "ade847": DatasetSpec(2000, "A847_0.pt", ignore=65535),
    "pc59": DatasetSpec(5104, "PC59_0.pt"),
    "pc459": DatasetSpec(5104, "PC459_0.pt", ignore=65535),
    "city19": DatasetSpec(500, "city19-classifier/city19.pt"),
}


def metadata(name):
    return json.loads(files("pgseg").joinpath("metadata", name + ".json").read_text(encoding="utf-8"))


def categories(dataset):
    return metadata("categories")[dataset]


def prompt_names(dataset):
    return [item.get("prompt", item["name"]) for item in categories(dataset)]


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
