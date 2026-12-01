"""Shared FLUX branch forward and PGSeg two-step inference."""

import hashlib
from pathlib import Path

import torch
from diffusers import FluxPipeline
from PIL import Image
from safetensors.torch import load_file

from ._flux import transformer as flux
from .palette import FOREGROUND, PALETTE, batches_of_classes, color_prompt, fuse, resize_labels

BASE_MODEL = "black-forest-labs/FLUX.1-dev"
RESOLUTION = 512
MODEL_CONFIG = {
    "generation_stage": "1",
    "internal_flow": "omini_mask_output",
    "branch_attention": {"mode": "logical_full_visible"},
    "share_branch_noise": False,
}


def stable_seed(*parts):
    digest = hashlib.sha256(":".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 63)


def load_base(base_model, device):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("PGSeg requires a CUDA GPU with bfloat16 support")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    pipeline = FluxPipeline.from_pretrained(str(base_model), torch_dtype=dtype).to(device)
    for model in (pipeline.transformer, pipeline.vae, pipeline.text_encoder, pipeline.text_encoder_2):
        model.requires_grad_(False).eval()
    return pipeline


def adapter_parameters(model):
    return {key: param for key, param in model.named_parameters()
            if ".lora_A.mask." in key or ".lora_B.mask." in key}


def adapter_key(key):
    return "transformer." + key.replace(".lora_A.mask.", ".lora_A.").replace(".lora_B.mask.", ".lora_B.")


def load_adapter(pipeline, adapter):
    path = Path(adapter)
    pipeline.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name="mask")
    exported = load_file(str(path))
    params = adapter_parameters(pipeline.transformer)
    keys = {adapter_key(key) for key in params}
    if len(params) != 686 or keys != set(exported):
        raise ValueError("Expected a PGSeg mask adapter with 686 tensors")
    for key, parameter in params.items():
        value = exported[adapter_key(key)]
        if value.shape != parameter.shape or value.dtype != torch.float32:
            raise ValueError(f"Unexpected adapter tensor shape or dtype: {key}")
        parameter.data = value.to(device=parameter.device).clone()
    pipeline.transformer.requires_grad_(False).eval()
    flux.activate_requested_adapters(pipeline.transformer, [None, "mask"])


def encode_text(pipeline, captions, prompts):
    return flux.encode_datamaker_merged_text_prompts(
        pipeline, prompt_clip=captions, prompt_t5_image=captions, prompt_t5_profile=prompts,
        prompt_clip_mask=prompts, device=pipeline.device, max_sequence_length=512,
        enable_token_attention_mask=True,
    )


def mask_velocity(pipeline, condition, mask, image_ids, text, timestep, group_mask):
    embedding, pooled_caption, pooled_mask, text_ids, attention = text
    guidance = torch.ones_like(timestep) if pipeline.transformer.config.guidance_embeds else None
    _, prediction = flux.transformer_forward_multi_output(
        pipeline.transformer,
        image_features=[condition, mask], text_features=[embedding],
        img_ids=[image_ids, image_ids], txt_ids=[text_ids],
        timesteps=[timestep, torch.zeros_like(timestep), timestep],
        pooled_projections=[pooled_caption, pooled_caption, pooled_mask],
        guidances=[guidance, guidance, guidance], adapters=[None, None, "mask"],
        token_attention_mask=flux.configure_datamaker_token_visibility(attention, MODEL_CONFIG),
        group_mask=group_mask, return_dict=False,
    )
    return prediction


def decode(pipeline, latents):
    unpacked = pipeline._unpack_latents(latents, RESOLUTION, RESOLUTION, pipeline.vae_scale_factor)
    physical = unpacked / pipeline.vae.config.scaling_factor + pipeline.vae.config.shift_factor
    return pipeline.vae.decode(physical, return_dict=False)[0]


def encode_vae_mode(pipeline, rgb, dtype):
    latent = pipeline.vae.encode((rgb * 2 - 1).to(dtype)).latent_dist.mode()
    latent = (latent - pipeline.vae.config.shift_factor) * pipeline.vae.config.scaling_factor
    return pipeline._pack_latents(latent, *latent.shape)


def correct_colors(rgb, requests):
    corrected = []
    for image, request in zip(rgb, requests, strict=True):
        allowed = {"black", *FOREGROUND[:len(request)]}
        colors = image.new_tensor([value for name, value in PALETTE.items() if name in allowed]) / 255
        pixels = image.permute(1, 2, 0)
        nearest = ((pixels[..., None, :] - colors) ** 2).sum(-1).argmin(-1)
        corrected.append(torch.where((nearest == 0)[..., None], pixels, colors[nearest]).permute(2, 0, 1))
    return torch.stack(corrected)


class PGSeg:
    def __init__(self, adapter, base_model=BASE_MODEL, device="cuda", batch_size=4):
        if batch_size < 1:
            raise ValueError("batch_size must be at least one")
        self.pipe = load_base(base_model, device)
        load_adapter(self.pipe, adapter)
        self.batch_size = batch_size
        self.group_mask = flux.build_datamaker_group_mask(self.pipe.device, model_config=MODEL_CONFIG)

    @torch.inference_mode()
    def predict(self, image, names, class_ids, caption="", seed=42):
        requests = batches_of_classes(class_ids)
        if not requests or len(set(class_ids)) != len(class_ids):
            raise ValueError("Supply at least one distinct foreground class")
        rgb = image.convert("RGB").resize((RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR)
        device = self.pipe.device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(stable_seed(seed, "condition"))
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(stable_seed(seed, "condition"))
            condition, image_ids = flux.encode_images(self.pipe, [rgb])
        masks = []
        for offset in range(0, len(requests), self.batch_size):
            batch = requests[offset:offset + self.batch_size]
            prompts = [color_prompt([names[k] for k in req], FOREGROUND[:len(req)]) for req in batch]
            text = encode_text(self.pipe, [caption] * len(batch), prompts)
            clean_image = condition.expand(len(batch), -1, -1)
            noise = torch.stack([
                torch.randn(condition.shape[1:], device=device, dtype=condition.dtype,
                            generator=torch.Generator(device=device).manual_seed(stable_seed(seed, "mask", offset + index)))
                for index in range(len(batch))
            ])
            masks.extend(self._sample(clean_image, noise, image_ids, text, batch))
        labels = fuse(masks, requests, len(names))
        return resize_labels(labels, image.size)

    def _sample(self, condition, noise, image_ids, text, requests):
        s, strength = 0.5, 0.25
        one = noise.new_ones(len(noise))
        first = mask_velocity(self.pipe, condition, noise, image_ids, text, one, self.group_mask)
        intermediate = (noise.float() + (s - 1) * first).to(noise.dtype)
        endpoint = (noise.float() - first).to(noise.dtype)
        raw = (decode(self.pipe, endpoint).float() / 2 + 0.5).clamp(0, 1)
        corrected = correct_colors(raw, requests)
        corrected_latent = encode_vae_mode(self.pipe, corrected, noise.dtype)
        raw_latent = encode_vae_mode(self.pipe, raw, noise.dtype)
        residual = corrected_latent.float() - raw_latent.float()
        probe = (intermediate.float() + strength * residual).to(noise.dtype)
        second = mask_velocity(self.pipe, condition, probe, image_ids, text, one * s, self.group_mask)
        final = (probe.float() - s * second).to(noise.dtype)
        return self.pipe.image_processor.postprocess(decode(self.pipe, final), output_type="pil")
