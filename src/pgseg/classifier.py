"""ConvNeXt-Tiny image-level classifier."""

import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import convnext_tiny

from .specs import categories, metadata


class ClassScorer(nn.Module):
    def __init__(self, count, local_weight=0.5, topk_fraction=0.1):
        super().__init__()
        network = convnext_tiny(weights=None)
        self.features = network.features
        self.global_norm = network.classifier[0]
        self.global_head = nn.Linear(768, count)
        self.local_head = nn.Conv2d(768, count, 1)
        self.local_weight = local_weight
        self.topk_fraction = topk_fraction

    def forward(self, images):
        features = self.features(images)
        pooled = self.global_norm(features.mean((2, 3), keepdim=True)).flatten(1)
        global_logits = self.global_head(pooled)
        local = self.local_head(features).flatten(2)
        count = max(1, math.ceil(local.shape[-1] * self.topk_fraction))
        local_logits = local.topk(count, dim=-1).values.mean(-1)
        return (1 - self.local_weight) * global_logits + self.local_weight * local_logits


class Classifier:
    def __init__(self, weight, device):
        saved = torch.load(weight, map_location="cpu", weights_only=True)
        config = saved["config"]
        self.device = torch.device(device)
        self.size = int(config["image_size"])
        self.count = len(saved["class_names"])
        self.model = ClassScorer(self.count, config["local_weight"], config["topk_fraction"])
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def scores(self, image):
        image = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BICUBIC)
        tensor = torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)
        mean = tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        tensor = ((tensor - mean) / std).unsqueeze(0).to(self.device)
        use_amp = self.device.type == "cuda"
        precision = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(self.device.type, dtype=precision, enabled=use_amp):
            logits = self.model(tensor)
        scores = logits[0].float().sigmoid().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Classifier returned nonfinite scores")
        return scores


def select(scores, threshold):
    ids = np.flatnonzero(scores >= np.float32(threshold)).tolist()
    return ids if ids else [int(scores.argmax())]


class CandidateClassifier:
    def __init__(self, dataset, weights, device, *, threshold):
        if not 0 <= threshold <= 1:
            raise ValueError("Expected a classifier probability in [0, 1]")
        self.dataset = dataset
        self.threshold = threshold
        self.primary = Classifier(weights[0], device)
        count = 171 if dataset == "coco81" else len(categories(dataset))
        if self.primary.count != count:
            raise ValueError(f"{dataset} classifier has {self.primary.count} classes, expected {count}")
        self.fine = Classifier(weights[1], device) if dataset == "pc59" else None
        if self.fine is not None:
            if self.fine.count != len(categories("pc459")):
                raise ValueError("Expected the 459-class classifier for PC-59 fine-to-coarse selection")
            self.coarse_indices = np.array(metadata("pc59_from_pc459"))

    def __call__(self, image):
        scores = self.primary.scores(image)
        if self.dataset == "coco81":
            return [index + 1 for index in select(scores[:80], self.threshold)]
        ids = select(scores, self.threshold)
        if self.fine is not None:
            mapped = self.fine.scores(image)[self.coarse_indices]
            ids = sorted(set(ids) | set(select(mapped, self.threshold)))
        return ids
