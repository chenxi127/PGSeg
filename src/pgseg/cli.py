"""Command-line entry points for setup, prediction, training and scoring."""

import argparse
import json
from pathlib import Path
import sys

from .specs import DATASETS, load_config, prompt_names
from .weights import WeightDownloadError


def add_model_flags(parser):
    parser.add_argument("--base-model", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)


def parser_for_commands():
    parser = argparse.ArgumentParser(prog="pgseg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Build a portable dataset manifest")
    prepare.add_argument("--dataset", choices=DATASETS, required=True)
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--split", choices=("train", "val"), default="val")
    prepare.add_argument("--output", type=Path, required=True)

    weights = sub.add_parser("weights", help="Download and verify PGSeg weights or benchmark classifiers")
    weights.add_argument("--dataset", choices=DATASETS, help="Fetch the classifiers for this benchmark")
    weights.add_argument("--weights-dir", type=Path)

    infer = sub.add_parser("infer", help="Segment an image using a supplied class list")
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--adapter", type=Path, help="Local adapter file (default: the released COCO-Stuff adapter)")
    infer.add_argument("--weights-dir", type=Path, default=Path("weights"))
    infer.add_argument("--classes", nargs="+", required=True)
    infer.add_argument("--caption", default="")
    infer.add_argument("--output", type=Path, required=True)
    add_model_flags(infer)

    evaluate = sub.add_parser("eval", help="Classify, segment and optionally score a benchmark")
    evaluate.add_argument("--config", type=Path, required=True)
    evaluate.add_argument("--data-root", type=Path, required=True)
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--weights-dir", type=Path, required=True)
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--predict-only", action="store_true")
    add_model_flags(evaluate)

    score = sub.add_parser("score", help="Score previously saved semantic PNGs on CPU")
    score.add_argument("--dataset", choices=DATASETS, required=True)
    score.add_argument("--data-root", type=Path, required=True)
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)

    sub.add_parser("train", help="Train a COCO-Stuff or ADE20K mask LoRA")
    return parser


def resolve_adapter(adapter, weights_dir, default):
    if adapter is None:
        adapter = weights_dir / default
        if not adapter.is_file():
            raise WeightDownloadError(f"Adapter weights missing: {adapter}. See Weights in the README.")
    elif not adapter.is_file():
        raise FileNotFoundError(adapter)
    return adapter


def run_prediction(args):
    from PIL import Image

    from .model import PGSeg
    from .palette import save_labels

    classes = args.classes
    if any(not name.strip() for name in classes) or len(set(classes)) != len(classes) or len(classes) >= 65535:
        raise ValueError("Supply distinct nonempty class names")
    with Image.open(args.image) as image:
        adapter = resolve_adapter(args.adapter, args.weights_dir, "coco-10k/mask.safetensors")
        segmenter = PGSeg(adapter, args.base_model, args.device, args.batch_size)
        labels = segmenter.predict(image, classes, list(range(len(classes))), args.caption, args.seed)
    save_labels(args.output, labels)
    args.output.with_suffix(".json").write_text(
        json.dumps({"classes": classes, "unassigned": len(classes)}, indent=2) + "\n", encoding="utf-8")


def evaluate(args):
    from PIL import Image

    from .classifier import CandidateClassifier
    from .data import read_manifest
    from .evaluation import score
    from .model import PGSeg, stable_seed
    from .palette import save_labels
    from .weights import classifier_files

    config = load_config(args.config)
    dataset = config["dataset"]
    rows = read_manifest(args.manifest, dataset, "val")
    names = prompt_names(dataset)
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    adapter = resolve_adapter(args.adapter, args.weights_dir, config["adapter"])
    weights = classifier_files(dataset, args.weights_dir, download=False)
    classifier = CandidateClassifier(dataset, weights, args.device, threshold=config["threshold"])
    segmenter = PGSeg(adapter, args.base_model, args.device, args.batch_size)
    args.output.mkdir(parents=True)
    predictions = args.output / "predictions"
    for index, row in enumerate(rows, 1):
        with Image.open(args.data_root / row["image"]) as image:
            ids = classifier(image)
            caption = row["caption"] if DATASETS[dataset].captions else ""
            labels = segmenter.predict(image, names, ids, caption, stable_seed(args.seed, row["image_id"]))
        save_labels(predictions / (row["image_id"] + ".png"), labels)
        if index % 100 == 0 or index == len(rows):
            print(f"{index}/{len(rows)}", flush=True)
    if not args.predict_only:
        metrics = score(dataset, rows, args.data_root, predictions)
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"mIoU {metrics['miou']:.2f}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "train":
        from .train import main as train

        return train(argv[1:])
    parser = parser_for_commands()
    args = parser.parse_args(argv)
    try:
        run_command(args)
    except WeightDownloadError as error:
        parser.exit(1, f"pgseg: {error}\n")


def run_command(args):
    if args.command == "prepare":
        from .data import prepare

        prepare(args.dataset, args.data_root, args.split, args.output)
    elif args.command == "weights":
        from .weights import classifier_files, download_weights

        if args.dataset:
            paths = classifier_files(args.dataset, args.weights_dir)
        else:
            paths = download_weights(args.weights_dir or Path("weights"))
        for path in paths:
            print(path)
    elif args.command == "infer":
        run_prediction(args)
    elif args.command == "eval":
        evaluate(args)
    elif args.command == "score":
        from .data import read_manifest
        from .evaluation import score

        rows = read_manifest(args.manifest, args.dataset, "val")
        print(json.dumps(score(args.dataset, rows, args.data_root, args.predictions), indent=2))


if __name__ == "__main__":
    main()
