"""Locate local classifiers or download approved DiGSeg assets by revision."""

import hashlib
from pathlib import Path

from .specs import DATASETS, metadata


def verify_file(path, expected):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def classifier_files(dataset, weights_dir, download=True):
    assets = metadata("weights")
    names = [DATASETS[dataset].classifier]
    if dataset == "pc59":
        names.append(DATASETS["pc459"].classifier)
    paths = []
    for name in names:
        candidate = weights_dir / name if weights_dir else None
        if candidate is None or not candidate.is_file():
            if not download or dataset == "city19":
                raise FileNotFoundError(f"Place {name} in the extracted weight directory and pass --weights-dir")
            from huggingface_hub import hf_hub_download

            if weights_dir:
                weights_dir.mkdir(parents=True, exist_ok=True)
            candidate = Path(hf_hub_download(
                repo_id=assets["digseg_repo"], filename=name, revision=assets["revision"],
                local_dir=weights_dir,
            ))
        verify_file(candidate, assets["classifiers"][name])
        paths.append(candidate)
    return paths
