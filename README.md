<h1 align="center">PGSeg</h1>

<p align="center">
  <strong>Color-Prompted Generative Segmentation<br>with Palette-Guided Refinement</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.10535"><img alt="PGSeg paper on arXiv: 2612.10535" src="https://img.shields.io/badge/arXiv-2612.10535-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" height="22"></a>
  <a href="https://huggingface.co/chenxihuatian/PGSeg"><img alt="PGSeg model on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Model-F5C842?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E" height="22"></a>
  <a href="#citation"><img alt="PGSeg BibTeX citation" src="https://img.shields.io/badge/Citation-BibTeX-2F6888?style=flat-square" height="22"></a>
</p>

<p align="center">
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

PGSeg generates segmentation masks directly from color prompts, using a finite
RGB palette to encode multiple classes in a single generation. In palette-guided
few-step inference, PGSeg matches the initial decoded mask against target
colors and feeds the resulting correction back into the latent state before the
second prediction.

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

### Weights

**Scripted download.** From the repository root, run the script below to download
and verify both PGSeg adapters and all benchmark classifiers.

```sh
hf auth login
bash scripts/download_weights.sh
```

**Manual download.** Get `PGSeg-weights-v0.1.0.zip` from one of these channels
and extract it into `weights/`.

- Model page and weights. [Hugging Face](https://huggingface.co/chenxihuatian/PGSeg)
- International mirror. [Google Drive](https://drive.google.com/file/d/1d8104qiS_1DlppPFnZIHmQWQ201Ctr4u/view)
- China mirror, extraction code `3vdp`. [Baidu Netdisk](https://pan.baidu.com/s/1d5XytexspdG3mnrJ1AFiMg?pwd=3vdp)

The archive provides the two adapters and the City-19 classifier. Download
the five remaining classifier files from DiGSeg and save them directly under
`weights/`, using the paths below. PC-59 uses both PASCAL Context classifiers.
[DiGSeg classifier files](https://huggingface.co/Hxh-zju/DiGSeg/tree/a8ef7749c485a9e38cd1f2875a6ecf31310d3bcd)

| Local path | Use |
| --- | --- |
| `weights/coco-10k/mask.safetensors` | COCO and open-vocabulary evaluation |
| `weights/ade-10k/mask.safetensors` | In-domain ADE20K evaluation |
| `weights/city19-classifier/city19.pt` | City-19 classifier |
| `weights/01.pt` | COCO-Object and COCO-Stuff classifier |
| `weights/02.pt` | ADE-150 classifier |
| `weights/A847_0.pt` | ADE-847 classifier |
| `weights/PC59_0.pt` | PC-59 classifier |
| `weights/PC459_0.pt` | PC-459 classifier, also used for PC-59 |

**FLUX.1-dev.** Accept the model terms on Hugging Face using the same account.
Inference, evaluation, and training download the base model
to the Hugging Face cache on first use. To use a local Diffusers copy, pass
`--base-model /path/to/FLUX.1-dev`. [FLUX.1-dev on Hugging Face](https://huggingface.co/black-forest-labs/FLUX.1-dev)

### Segment an image

```sh
pgseg infer --image photo.jpg \
  --classes person bicycle "traffic light" --output runs/photo.png
```

The output is a native-size integer PNG. The accompanying JSON lists class
names in ID order and gives the ID for unassigned pixels. Pass
`--adapter /path/to/mask.safetensors` to use a different local adapter.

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
by default. Set `NPROC_PER_NODE` to 1, 2, 4, or 8 to match your GPU count. Both recipes
train a rank-32 mask LoRA for 10,000 updates at 512×512 with global batch size
16. The output directories contain inference adapters at the configured
checkpoint intervals. Training starts from FLUX.1-dev and initializes a new LoRA.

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

## Acknowledgements

PGSeg adapts FLUX conditioning code from [OminiControl](https://github.com/Yuanshi9815/OminiControl)
and uses classifiers released by [DiGSeg](https://github.com/huaxh6/DiGSeg)
for several benchmark evaluations.

## License

PGSeg code is released under the Apache License 2.0. [License](LICENSE)

## Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{guo2026pgseg,
  title = {{PGSeg}: Color-Prompted Generative Segmentation with Palette-Guided Refinement},
  author = {Xiangtian Guo and Zhenyuan Chen and Xiang Li and Ming-Ming Cheng},
  year = {2026},
  eprint = {2612.10535},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.10535}
}
```
