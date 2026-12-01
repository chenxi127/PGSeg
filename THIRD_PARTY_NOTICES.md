# Third-party notices

The branch-forward code under `src/pgseg/_flux/` is adapted from
[OminiControl](https://github.com/Yuanshi9815/OminiControl), copyright 2024
Zhenxiong Tan, under the Apache License 2.0. The PGSeg version includes changes
to branch visibility, adapter routing and inference packaging. See
[LICENSE](LICENSE).

The ConvNeXt-Tiny classifier architecture is compatible with
[DiGSeg](https://github.com/huaxh6/DiGSeg) checkpoints. PGSeg obtains the
classifiers from the authors' original model repository.

The PGSeg adapters require [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev).
The weight bundle includes the FLUX.1-dev non-commercial license and
attribution notice. The City-19 classifier uses data from the
[Cityscapes Dataset](https://www.cityscapes-dataset.com/license/).
