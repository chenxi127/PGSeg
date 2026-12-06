<h1 align="center">PGSeg</h1>

<p align="center">
  <strong>Color-Prompted Generative Segmentation<br>with Palette-Guided Refinement</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/chenxixx/PGSeg"><img alt="PGSeg model on Hugging Face" src="assets/badge-flux.png" height="22"></a>
  <a href="https://drive.google.com/file/d/1d8104qiS_1DlppPFnZIHmQWQ201Ctr4u/view"><img alt="PGSeg weights on Google Drive" src="assets/badge-google-drive.png" height="22"></a>
  <a href="https://pan.baidu.com/s/1d5XytexspdG3mnrJ1AFiMg?pwd=3vdp"><img alt="PGSeg weights on Baidu Netdisk" src="assets/badge-baidu-netdisk.png" height="22"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#datasets">Datasets</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#results">Results</a>
</p>

<p align="center">
  <a href="assets/pgseg-overview.png"><img src="assets/pgseg-overview.png" width="100%" alt="PGSeg overview showing mask LoRA training, image-conditioned color prompts, and two-step palette-guided refinement"></a>
</p>

PGSeg adapts FLUX.1-dev with a mask-branch LoRA to generate a joint RGB mask for
up to four classes per request. It corrects the initial prediction using the
prompt colors and feeds that correction back before the second denoising step.

## Quick Start

### Install

The commands below use Python 3.12 on Linux with an NVIDIA GPU that supports
bfloat16. PGSeg supports Python 3.10–3.12.

**1. Create a Python environment**

```sh
git clone https://github.com/chenxi127/PGSeg.git
cd PGSeg
python3.12 -m venv .venv
source .venv/bin/activate
```

**2. Install PyTorch 2.6.0 and TorchVision 0.21.0**

Use the CUDA 12.4 wheels with a compatible NVIDIA driver. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v260)

```sh
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

**3. Install PGSeg and its dependencies**

From the repository root, install [requirements.txt](requirements.txt). The
dependency versions are declared in [pyproject.toml](pyproject.toml).

```sh
python -m pip install -r requirements.txt
pgseg --help
```

Accept the FLUX.1-dev terms and authenticate with Hugging Face, or pass
`--base-model /path/to/FLUX.1-dev` to use a local copy. [FLUX.1-dev on Hugging Face](https://huggingface.co/black-forest-labs/FLUX.1-dev)

### Weights

Download `PGSeg-weights-v0.1.0.zip` and extract it into `weights/`. The archive
includes both PGSeg adapters, the City-19 classifier, and their license and
attribution notices.

- Model page and weights. [Hugging Face](https://huggingface.co/chenxixx/PGSeg)
- International mirror. [Google Drive](https://drive.google.com/file/d/1d8104qiS_1DlppPFnZIHmQWQ201Ctr4u/view)
- China mirror, extraction code `3vdp`. [Baidu Netdisk](https://pan.baidu.com/s/1d5XytexspdG3mnrJ1AFiMg?pwd=3vdp)

| File | Use |
| --- | --- |
| `weights/coco-10k/mask.safetensors` | COCO and open-vocabulary evaluation |
| `weights/ade-10k/mask.safetensors` | In-domain ADE20K evaluation |
| `weights/city19-classifier/city19.pt` | City-19 candidate classes |

The other classifiers are downloaded and verified automatically during
evaluation. To fetch the PC-59 and PC-459 checkpoints in advance, run
`pgseg weights --dataset pc59 --weights-dir weights`. [DiGSeg classifiers](https://huggingface.co/Hxh-zju/DiGSeg/tree/main)

### Segment an image

```sh
pgseg infer --image photo.jpg --adapter weights/coco-10k/mask.safetensors \
  --classes person bicycle "traffic light" --output runs/photo.png
```

The output is a native-size integer PNG. The accompanying JSON lists class
names in ID order and gives the ID for unassigned pixels.

## Datasets

See the [dataset setup guide](docs/DATASETS.md) for downloads and the directory layout used for training and evaluation.

## Evaluation

The scripts build a validation manifest and save predictions and metrics in a
new output directory.

| Evaluation | Script |
| --- | --- |
| COCO-Object 81 | [coco81.sh](scripts/eval/coco81.sh) |
| COCO-Stuff 171 | [coco171.sh](scripts/eval/coco171.sh) |
| ADE-150 open-vocabulary evaluation with the COCO adapter | [ade150.sh](scripts/eval/ade150.sh) |
| ADE20K evaluation with the ADE adapter | [ade20k.sh](scripts/eval/ade20k.sh) |
| ADE20K-Full 847 | [ade847.sh](scripts/eval/ade847.sh) |
| PASCAL Context 59 | [pc59.sh](scripts/eval/pc59.sh) |
| PASCAL Context 459 | [pc459.sh](scripts/eval/pc459.sh) |
| Cityscapes 19 | [city19.sh](scripts/eval/city19.sh) |

```sh
bash scripts/eval/coco171.sh data weights runs/coco171
bash scripts/eval/ade150.sh data weights runs/ade150
bash scripts/eval/ade20k.sh data weights runs/ade20k
```

Both ADE scripts use the 150-class ADE20K validation labels. To evaluate your
own ADE checkpoint, pass `--adapter /path/to/mask.safetensors` to `ade20k.sh`.
Add `--predict-only` to save predictions for later scoring with `pgseg score`.
Each script saves a manifest as `OUTPUT_DIR.manifest.jsonl` next to the output
directory.

To run all eight evaluation configurations, use
`bash scripts/reproduce_main.sh data weights runs/main`.

## Training

```sh
bash scripts/train/coco-stuff.sh data runs/train-coco
bash scripts/train/ade20k.sh data runs/train-ade
```

Each script builds a training manifest and launches `torchrun` on four GPUs
by default. Set `NPROC_PER_NODE` to use a different GPU count. Both recipes
train a rank-32 mask LoRA for 10,000 updates at 512×512 with global batch size
16. The output directories contain inference adapters at the configured
checkpoint intervals.

## Results

The paper reports mIoU (%) on the validation splits.

### Semantic segmentation

| Benchmark | Adapter training data | mIoU |
| --- | --- | ---: |
| COCO-Object (81 classes) | COCO-Stuff | **66.36** |
| COCO-Stuff (171 classes) | COCO-Stuff | **54.41** |
| ADE20K (150 classes) | ADE20K | **64.41** |

### Open-vocabulary transfer

One COCO-Stuff-trained PGSeg adapter is used across all five target vocabularies.

| Target vocabulary | PGSeg mIoU |
| --- | ---: |
| A-150 | 46.69 |
| A-847 | 22.13 |
| PC-59 | 66.45 |
| PC-459 | 35.43 |
| City-19 | 42.47 |
| **Mean** | **42.63** |

## License

PGSeg code is released under the Apache License 2.0. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
