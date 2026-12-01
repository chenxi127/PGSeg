"""Train the PGSeg mask adapter on COCO-Stuff or ADE20K."""

import argparse
from itertools import islice
import os
from pathlib import Path
import random

from .specs import load_config, prompt_names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--steps", type=int, help="Stop after this many optimizer updates")
    args = parser.parse_args(argv)
    train(args, load_config(args.config))


def train(args, config):
    import numpy as np
    from PIL import Image
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, Dataset, DistributedSampler
    from peft import LoraConfig
    from safetensors.torch import save_file

    from ._flux import transformer as flux
    from .data import label_lookup, read_labels, read_manifest
    from .model import MODEL_CONFIG, RESOLUTION, adapter_key, adapter_parameters, encode_text, load_base, mask_velocity, stable_seed
    from .palette import FOREGROUND, PALETTE, color_prompt

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Mask LoRA training requires CUDA with bfloat16 support")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")

    class MaskRequests(Dataset):
        def __init__(self, root, manifest, dataset):
            self.root = root
            self.rows = read_manifest(manifest, dataset, "train")
            self.lookup = label_lookup(dataset)
            self.names = prompt_names(dataset)
            self.epoch = 0
            self.indices = [
                (image, start) for image, row in enumerate(self.rows)
                for start in range(0, len(row["class_ids"]), len(FOREGROUND))
            ]

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            image_index, start = self.indices[index]
            row = self.rows[image_index]
            order_rng = random.Random(stable_seed(config["seed"], self.epoch, row["image_id"]))
            classes = row["class_ids"].copy()
            order_rng.shuffle(classes)
            requested = classes[start:start + len(FOREGROUND)]
            color_rng = random.Random(stable_seed(config["seed"], self.epoch, index, "colors"))
            colors = color_rng.sample(FOREGROUND, len(requested))

            with Image.open(self.root / row["image"]) as source:
                image = source.convert("RGB").resize((RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR)
            labels = read_labels(self.root / row["label"], self.lookup)
            labels = np.asarray(Image.fromarray(labels.astype(np.int32)).resize(
                (RESOLUTION, RESOLUTION), Image.Resampling.NEAREST))
            mask = np.zeros((RESOLUTION, RESOLUTION, 3), dtype=np.uint8)
            for label, color in zip(requested, colors, strict=True):
                mask[labels == label] = PALETTE[color]
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
            mask_tensor = torch.from_numpy(mask).permute(2, 0, 1).float() / 255
            prompt = color_prompt([self.names[label] for label in requested], colors)
            return image_tensor, mask_tensor, row["caption"], prompt

    class MaskTrainer(nn.Module):
        def __init__(self, pipe):
            super().__init__()
            self.pipe = pipe
            self.transformer = pipe.transformer
            self.group_mask = flux.build_datamaker_group_mask(device, model_config=MODEL_CONFIG)

        def forward(self, images, masks, captions, instructions):
            with torch.no_grad():
                condition, image_ids = flux.encode_images(self.pipe, images)
                clean, _ = flux.encode_images(self.pipe, masks)
                text = encode_text(self.pipe, list(captions), list(instructions))
                timestep = sample_timesteps(torch.rand(len(clean), device=device), config["pure_noise_probability"], config["long_tail_shape"])
                noise = torch.randn_like(clean)
                t = timestep[:, None, None].to(clean.dtype)
                noisy = (1 - t) * clean + t * noise
            prediction = mask_velocity(self.pipe, condition, noisy, image_ids, text, timestep, self.group_mask)
            return torch.nn.functional.mse_loss(prediction.float(), (noise - clean).float())

    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("high")
    per_gpu = config["per_gpu_batch"]
    divisor = per_gpu * world
    if config["global_batch"] % divisor:
        raise ValueError("global_batch must be divisible by per_gpu_batch × number of GPUs")
    accumulate = config["global_batch"] // divisor
    total = int(config["steps"])
    stop = total if args.steps is None else args.steps
    if not 0 < stop <= total or not 0 < config["warmup"] < total - 1:
        raise ValueError("Invalid optimizer update or warmup count")
    dataset = MaskRequests(args.data_root, args.manifest, config["dataset"])
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=config["seed"], drop_last=True)
    loader = DataLoader(dataset, batch_size=per_gpu, sampler=sampler, drop_last=True,
                        num_workers=config["workers"], pin_memory=True)
    usable = len(loader) - len(loader) % accumulate
    if not usable:
        raise ValueError("Training set does not contain enough requests for one global batch")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()

    pipe = load_base(args.base_model, device)
    lora = LoraConfig(r=32, lora_alpha=32, init_lora_weights="gaussian", target_modules=config["lora_targets"])
    pipe.transformer.add_adapter(lora, adapter_name="mask")
    pipe.transformer.gradient_checkpointing = True
    flux.activate_requested_adapters(pipe.transformer, [None, "mask"])
    params = adapter_parameters(pipe.transformer)
    if len(params) != 686:
        raise ValueError(f"Expected 686 mask LoRA tensors, got {len(params)}")
    pipe.transformer.requires_grad_(False)
    for param in params.values():
        param.data = param.data.float()
        param.requires_grad_(True)
    model = MaskTrainer(pipe).train()
    runner = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model
    optimizer = torch.optim.AdamW(params.values(), lr=config["peak_lr"], betas=(0.9, 0.999), weight_decay=0.01)
    torch.manual_seed(config["seed"] + 47000 + rank)
    update = 0
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    while update < stop:
        sampler.set_epoch(epoch)
        dataset.epoch = epoch
        for microstep, (images, masks, captions, prompts) in enumerate(islice(loader, usable), start=1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = runner(images.to(device, non_blocking=True), masks.to(device, non_blocking=True), captions, prompts)
            (loss / accumulate).backward()
            if microstep % accumulate:
                continue
            update += 1
            torch.nn.utils.clip_grad_norm_(params.values(), 0.5)
            optimizer.param_groups[0]["lr"] = learning_rate(update, config)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if rank == 0 and (update % 10 == 0 or update == stop):
                print(f"step {update}/{stop}  loss {loss.item():.6f}", flush=True)
            if rank == 0 and (update % config["save_every"] == 0 or update == stop):
                directory = args.output / f"step-{update:05d}"
                directory.mkdir()
                tensor_map = {adapter_key(key): param.detach().cpu().contiguous() for key, param in params.items()}
                temp = directory / "mask.tmp.safetensors"
                save_file(tensor_map, str(temp), metadata={"format": "pt"})
                temp.replace(directory / "mask.safetensors")
            if update == stop:
                break
        epoch += 1
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def sample_timesteps(uniform, pure_probability, shape):
    import torch

    if pure_probability == 1.0:
        return torch.ones_like(uniform)
    tail = ((uniform - pure_probability) / (1 - pure_probability)).clamp(1e-5, 1 - 1e-5)
    value = 1 - shape * torch.sqrt(tail / (1 + shape * shape - tail))
    return torch.where(uniform < pure_probability, torch.ones_like(uniform), value)


def learning_rate(update, config):
    warmup = config["warmup"]
    peak, floor = config["peak_lr"], config["final_lr"]
    if update <= warmup:
        return peak * update / warmup
    progress = min((update - warmup - 1) / (config["steps"] - warmup - 1), 1)
    return floor + (peak - floor) * (1 - progress)


if __name__ == "__main__":
    main()
