# Datasets

```text
data/
├── coco/
│   ├── train2017/                       # JPEG images for COCO-Stuff training
│   ├── val2017/                         # JPEG images for COCO evaluation
│   ├── annotations/
│   │   ├── captions_train2017.json
│   │   └── captions_val2017.json
│   └── stuffthingmaps/
│       ├── train2017/                   # Indexed PNG labels
│       └── val2017/                     # Indexed PNG labels
├── ade/
│   ├── ADEChallengeData2016/            # ADE-150
│   │   ├── images/
│   │   │   ├── training/
│   │   │   └── validation/
│   │   └── annotations/
│   │       ├── training/                # Indexed PNG labels
│   │       └── validation/              # Indexed PNG labels
│   └── ADE20K_2021_17_01/               # ADE-847
│       ├── images_detectron2/
│       │   └── validation/              # Converted JPEG images
│       └── annotations_detectron2/
│           └── validation/              # 16-bit TIFF labels
├── pascal_ctx_d2/                       # PC-59 and PC-459
│   ├── images/
│   │   └── validation/                  # Shared JPEG images
│   ├── annotations_ctx59/
│   │   └── validation/                  # Indexed PNG labels
│   └── annotations_ctx459/
│       └── validation/                  # 16-bit TIFF labels
└── cityscapes/                          # City-19
    ├── leftImg8bit/
    │   └── val/<city>/                   # *_leftImg8bit.png
    └── gtFine/
        └── val/<city>/                   # *_gtFine_labelIds.png
```

Pass `data` as the data root in the README commands, or substitute your own root
path. Each evaluation uses its validation files. PGSeg training uses the COCO
or ADE-150 training files shown above.

## COCO-Object 81 and COCO-Stuff 171

Both evaluations use the same 5,000 validation images, captions, and indexed
PNG labels. PGSeg maps the raw label IDs to the vocabulary for each evaluation.

| Download | Where to put the files |
| --- | --- |
| `val2017.zip` and, for COCO-Stuff training, `train2017.zip`. [Official COCO downloads](https://cocodataset.org/#download) | Extract the JPEG folders directly under `data/coco/`. |
| `annotations_trainval2017.zip`. [Official COCO downloads](https://cocodataset.org/#download) | Keep the required `captions_val2017.json` and, for training, `captions_train2017.json` in `data/coco/annotations/`. |
| `stuffthingmaps_trainval2017.zip`. [Official COCO-Stuff downloads](https://github.com/nightrome/cocostuff#downloads) | Place the raw `train2017/` and `val2017/` label folders in `data/coco/stuffthingmaps/`. |

## ADE20K 150

Download [ADEChallengeData2016.zip](https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip)
from MIT and extract it into `data/ade/`. Both ADE-150 evaluation profiles use
the 2,000 JPEGs in `ADEChallengeData2016/images/validation/` and their original
indexed PNGs in `ADEChallengeData2016/annotations/validation/`. For training,
keep the corresponding `images/training/` and `annotations/training/` folders.

## ADE20K-Full 847

Register with MIT CSAIL and download the `ADE20K_2021_17_01` release. Extract it
into `data/ade/`, keeping the release directory and its `index_ade20k.pkl`.
[Official ADE20K download instructions](https://github.com/CSAILVision/ADE20K#download)

From the ODISE repository, point `DETECTRON2_DATASETS` to the absolute path of
your `data/` directory and run `python datasets/prepare_ade20k_full_sem_seg.py`.
Use the converter's paired validation JPEGs and 16-bit TIFF labels in
`images_detectron2/validation/` and `annotations_detectron2/validation/` under
`data/ade/ADE20K_2021_17_01/`. PGSeg expects 2,000 pairs.
[ODISE A-847 preparation](https://github.com/NVlabs/ODISE/blob/main/datasets/README.md#ade20k-fulla-847)

## PASCAL Context 59 and 459

Use the PASCAL VOC 2010 JPEG images and the PASCAL Context annotations.

| Download | Where to put the files before conversion |
| --- | --- |
| VOC 2010 training and validation archive. [Official PASCAL VOC 2010 download](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2010/index.html#devkit) | Extract into `data/` to get `data/VOCdevkit/VOC2010/JPEGImages/`. |
| `trainval.tar.gz` for PC-459. [Official PASCAL Context downloads](https://cs.stanford.edu/~roozbeh/pascal-context/) | Extract the `.mat` labels into `data/VOCdevkit/VOC2010/trainval/`. |
| `trainval_merged.json` for the split and PC-59 labels. [ODISE download instructions](https://github.com/NVlabs/ODISE/blob/main/datasets/README.md#pascal-context-pc-59) | Save it as `data/VOCdevkit/VOC2010/trainval_merged.json`. |

From the ODISE repository, set `DETECTRON2_DATASETS` to the absolute path of
`data/` and follow the upstream Detail API setup. Run
`python datasets/prepare_pascal_ctx_sem_seg.py` first. It creates the shared
`pascal_ctx_d2/images/validation/` folder and the PC-59 PNGs in
`pascal_ctx_d2/annotations_ctx59/validation/`. For PC-459, then run
`python datasets/prepare_pascal_ctx_full_sem_seg.py` to produce 16-bit TIFFs in
`pascal_ctx_d2/annotations_ctx459/validation/`. Both evaluations use the same
5,104 validation images.
[ODISE PC-59 and PC-459 preparation](https://github.com/NVlabs/ODISE/blob/main/datasets/README.md#pascal-context-pc-59)

## Cityscapes 19

Sign in to download `leftImg8bit_trainvaltest.zip` and
`gtFine_trainvaltest.zip`. Extract both into `data/cityscapes/`, preserving
`leftImg8bit/val/<city>/` and `gtFine/val/<city>/`. PGSeg uses 500 validation
images and maps the original
`*_gtFine_labelIds.png` files to the 19 evaluation classes.
[Official Cityscapes downloads](https://www.cityscapes-dataset.com/downloads/)

## Check the dataset

Evaluation and training scripts build their own JSONL manifests. To check a
layout before running a model, call `pgseg prepare` directly.

```sh
pgseg prepare --dataset pc459 --data-root data --output data/manifests/pc459-val.jsonl
pgseg prepare --dataset ade150 --split train --data-root data --output data/manifests/ade150-train.jsonl
```

The command checks image counts, image–label pairs, and matching dimensions.
It records paths relative to the data root and leaves the label files intact.
The evaluator uses 65535 as the ignore value for A-847 and PC-459, so class 255
in PC-459 must be preserved. COCO-Object scores background as a class.
[GroupViT conversion](https://github.com/NVlabs/GroupViT/blob/main/convert_dataset/convert_coco_object.py)

The loader also accepts COCO JPEGs under `coco/images/{train,val}2017/`, raw
COCO semantic PNGs under `coco/annotations/{train,val}2017/`, and either ADE
release directory directly under the data root.
