"""Locate and verify PGSeg and classifier weights."""

import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .specs import DATASETS, metadata


class WeightDownloadError(RuntimeError):
    pass


def verify_file(path, expected):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def _hub_file(repo, name, **kwargs):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import OfflineModeIsEnabled
    from requests.exceptions import RequestException

    try:
        return Path(hf_hub_download(repo_id=repo, filename=name, **kwargs))
    except (OSError, OfflineModeIsEnabled, RequestException) as error:
        raise WeightDownloadError(f"Could not download {name} from {repo} ({type(error).__name__}).") from None


def _release_files(weights_dir, assets):
    release = assets["release"]
    city_classifier = DATASETS["city19"].classifier
    checksums = {**release["adapters"], city_classifier: assets["classifiers"][city_classifier]}
    missing = [name for name in checksums if not (weights_dir / name).is_file()]
    if missing:
        _install_release(weights_dir, release, [*missing, *release["documents"]])
    for name, checksum in checksums.items():
        verify_file(weights_dir / name, checksum)
    return [weights_dir / name for name in checksums]


def _install_release(weights_dir, release, members):
    archive = weights_dir / release["archive"]
    if not archive.is_file():
        archive = _hub_file(release["repo"], archive.name)
    try:
        verify_file(archive, release["sha256"])
        weights_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(archive) as bundle, TemporaryDirectory(dir=weights_dir) as staging:
            missing = [name for name in members if not (weights_dir / name).is_file()]
            for name in missing:
                bundle.extract(name, staging)
            for name in missing:
                _install_file(Path(staging) / name, weights_dir / name)
    except (ValueError, BadZipFile, KeyError) as error:
        raise WeightDownloadError(f"Could not verify or extract {archive.name}. {error}") from None
    except OSError as error:
        raise WeightDownloadError(f"Could not install PGSeg weights in {weights_dir}. {error}") from None


def _install_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.hardlink_to(source)
    except FileExistsError:
        if not target.is_file():
            raise


def _classifier_file(assets, name, weights_dir, download):
    candidate = weights_dir / name if weights_dir is not None else None
    checksum = assets["classifiers"][name]
    if candidate is None or not candidate.is_file():
        if not download or name == DATASETS["city19"].classifier:
            raise WeightDownloadError(f"Classifier weights missing: {candidate or name}. See Weights in the README.")
        cached = _hub_file(assets["digseg_repo"], name, revision=assets["revision"])
        if candidate is None:
            candidate = cached
        else:
            weights_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=weights_dir) as staging:
                staged = Path(staging) / name
                copyfile(cached, staged)
                _verify_classifier(staged, name, checksum)
                _install_file(staged, candidate)
    _verify_classifier(candidate, name, checksum)
    return candidate


def _verify_classifier(path, name, checksum):
    try:
        verify_file(path, checksum)
    except (OSError, ValueError) as error:
        raise WeightDownloadError(f"Could not verify classifier {name}. {error}") from None


def classifier_files(dataset, weights_dir, download=True):
    assets = metadata("weights")
    names = [DATASETS[dataset].classifier]
    if dataset == "pc59":
        names.append(DATASETS["pc459"].classifier)
    return [_classifier_file(assets, name, weights_dir, download) for name in names]


def download_weights(weights_dir):
    assets = metadata("weights")
    paths = _release_files(weights_dir, assets)
    city_classifier = DATASETS["city19"].classifier
    paths.extend(_classifier_file(assets, name, weights_dir, download=True)
                 for name in assets["classifiers"] if name != city_classifier)
    return paths
