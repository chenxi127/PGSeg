# Dataset setup

Choose one root directory and keep the upstream image and label files there.
PGSeg builds JSONL indexes with paths relative to that root. The COCO
configurations share one image tree. The PASCAL Context configurations share
one validation image tree.

| Dataset ID | Validation images | Source and label format |
| --- | ---: | --- |
| `coco81` | 5,000 | [COCO 2017](https://cocodataset.org/#download) and [COCO-Stuff](https://github.com/nightrome/cocostuff). PGSeg derives the 80 foreground classes and background from raw Stuff PNGs. |
| `coco171` | 5,000 | Raw COCO-Stuff train/val 2017 PNGs. The loader maps original IDs to the 171 contiguous class IDs. |
| `ade150` | 2,000 | [ADEChallengeData2016](https://ade20k.csail.mit.edu/). Use the original indexed PNGs. |
| `ade847` | 2,000 | [ADE20K-Full](https://ade20k.csail.mit.edu/request_data/). Prepare validation RGBs and 16-bit TIFFs using the [ODISE A-847 recipe](https://github.com/NVlabs/ODISE/blob/main/datasets/README.md). |
| `pc59` | 5,104 | [PASCAL Context](https://www.cs.stanford.edu/~roozbeh/pascal-context/). Use the [ODISE PC-59 preparation](https://github.com/NVlabs/ODISE/blob/main/datasets/README.md) to produce `pascal_ctx_d2`. |
| `pc459` | 5,104 | Run the ODISE PC-459 preparation into the same `pascal_ctx_d2`. Category 255 is valid in these 16-bit TIFFs. |
| `city19` | 500 | [Cityscapes](https://www.cityscapes-dataset.com/downloads/). Extract `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip`. The loader maps the original `labelIds` to the 19 evaluation IDs. |

```text
data/
  coco/
    train2017/
    val2017/
    annotations/
      captions_train2017.json
      captions_val2017.json
    stuffthingmaps/
      train2017/
      val2017/
  ade/
    ADEChallengeData2016/
      images/{training,validation}/
      annotations/{training,validation}/
    ADE20K_2021_17_01/
      images_detectron2/validation/
      annotations_detectron2/validation/
  pascal_ctx_d2/
    images/validation/
    annotations_ctx59/validation/
    annotations_ctx459/validation/
  cityscapes/
    leftImg8bit/val/<city>/
    gtFine/val/<city>/
```

For COCO, `coco/images/{train,val}2017/` is also supported. Raw semantic PNGs
can instead go under `coco/annotations/{train,val}2017/`. The ADE directories
may also be placed directly under the data root. COCO uses the first caption
for each image in the official JSON file. The other benchmarks use an empty
caption.

```sh
pgseg prepare --dataset pc459 --data-root data --output data/manifests/pc459-val.jsonl
pgseg prepare --dataset ade150 --split train --data-root data --output data/manifests/ade150-train.jsonl
```

The preparation command checks split counts, pairs, and image/label dimensions.
It keeps native labels intact on disk. The evaluator ignores label 255 for
8-bit ignore-based datasets and 65535 for A-847 and PC-459. COCO-Object uses a
scored background class following the
[GroupViT conversion](https://github.com/NVlabs/GroupViT/blob/main/convert_dataset/convert_coco_object.py).
