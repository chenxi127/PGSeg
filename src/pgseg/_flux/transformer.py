# Derived from OminiControl. Copyright 2024 Zhenxiong Tan.
# SPDX-License-Identifier: Apache-2.0

import os
import torch
from typing import List, Union, Optional, Dict, Any, Tuple

from diffusers.pipelines import FluxPipeline
from diffusers.pipelines.flux.pipeline_flux import FluxTransformer2DModel
from diffusers.models.attention_processor import Attention, F
from diffusers.models.embeddings import apply_rotary_emb
from .compile_ops import exact_norm, exact_rotary
from diffusers.models.normalization import AdaLayerNormZero, AdaLayerNormZeroSingle
from diffusers.models.attention import FeedForward
from torch.nn.modules import module as torch_module

from peft.tuners.tuners_utils import BaseTunerLayer
from peft.tuners.lora.layer import Linear as LoraLinear
from accelerate.utils import is_torch_version

from contextlib import contextmanager


def clip_hidden_states(hidden_states: torch.FloatTensor) -> torch.FloatTensor:
    if hidden_states.dtype == torch.float16:
        hidden_states = hidden_states.clip(-65504, 65504)
    return hidden_states


def encode_images(pipeline: FluxPipeline, images: torch.Tensor):
    """
    Encodes the images into tokens and ids for FLUX pipeline.
    """
    images = pipeline.image_processor.preprocess(images)
    images = images.to(pipeline.device).to(pipeline.dtype)
    images = pipeline.vae.encode(images).latent_dist.sample()
    images = (
        images - pipeline.vae.config.shift_factor
    ) * pipeline.vae.config.scaling_factor
    images_tokens = pipeline._pack_latents(images, *images.shape)
    images_ids = pipeline._prepare_latent_image_ids(
        images.shape[0],
        images.shape[2],
        images.shape[3],
        pipeline.device,
        pipeline.dtype,
    )
    if images_tokens.shape[1] != images_ids.shape[0]:
        images_ids = pipeline._prepare_latent_image_ids(
            images.shape[0],
            images.shape[2] // 2,
            images.shape[3] // 2,
            pipeline.device,
            pipeline.dtype,
        )
    return images_tokens, images_ids


def parse_datamaker_branch_attention(
    model_config: Optional[Dict[str, Any]] = None,
) -> tuple[str, Dict[str, Any]]:
    model_config = model_config or {}
    branch_config = model_config.get("branch_attention")
    if not isinstance(branch_config, dict):
        raise ValueError(
            "model.branch_attention must be a mapping, e.g. "
            "{mode: 'causal'}."
        )
    mode = str(branch_config.get("mode", "causal")).strip().lower()
    return mode, branch_config


def build_datamaker_group_mask(
    device: torch.device,
    model_config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Physical [text, image, mask] mask for logical causal order image -> text -> mask."""
    branch_attention, branch_options = parse_datamaker_branch_attention(model_config)
    if branch_attention in {"full", "open", "all", "all_open", "logical_full_visible"}:
        return torch.ones((3, 3), dtype=torch.bool, device=device)
    if branch_attention == "logical_condition_prefix":
        return torch.tensor([[True, True, False], [True, True, False],
                             [True, True, True]], dtype=torch.bool, device=device)
    if branch_attention not in {"causal", "causal_image_mask", "causal_image_see_mask"}:
        raise ValueError(
            "datamaker mask currently supports branch_attention='causal', "
            "'causal_image_mask', or 'full'."
        )
    # transformer_forward_multi_output physically concatenates branches as
    # [text, image, mask].  The desired logical causal order is image -> text
    # -> mask, so rows are query branches and columns are visible key branches:
    # text can see image + text, image can only see image, mask can see all.
    group_mask = torch.tensor(
        [
            [True, True, False],
            [False, True, False],
            [True, True, True],
        ],
        dtype=torch.bool,
        device=device,
    )
    if branch_attention in {"causal_image_mask", "causal_image_see_mask"}:
        group_mask[1, 2] = True
    return group_mask


def configure_datamaker_token_visibility(token_mask_info, model_config):
    """Keep merged T5/CLIP conditioning; only select DiT token visibility."""
    branch_attention, _ = parse_datamaker_branch_attention(model_config or {})
    if branch_attention not in {"logical_full_visible", "logical_condition_prefix"}:
        return token_mask_info
    if not token_mask_info.get("enabled", False):
        raise ValueError("Logical attention ablations require merged text and token span metadata.")
    result = dict(token_mask_info)
    result["mode"] = "all_valid_text"
    result["branch_attention"] = branch_attention
    return result


def _resolve_adapter_name(adapter: Optional[Union[str, List[str]]]) -> Optional[str]:
    if isinstance(adapter, list):
        return adapter[0] if adapter else None
    return adapter


def _as_prompt_list(prompt: Union[str, List[str], Tuple[str, ...]]) -> List[str]:
    if isinstance(prompt, str):
        return [prompt]
    return [str(item) for item in prompt]


def encode_datamaker_merged_text_prompts(
    pipeline: FluxPipeline,
    prompt_clip: Union[str, List[str]],
    prompt_t5_image: Union[str, List[str]],
    prompt_t5_profile: Optional[Union[str, List[str]]] = None,
    prompt_clip_mask: Optional[Union[str, List[str]]] = None,
    device: Optional[torch.device] = None,
    num_images_per_prompt: int = 1,
    max_sequence_length: int = 512,
    enable_token_attention_mask: bool = False,
):
    device = device or pipeline._execution_device
    prompt_t5_profile = prompt_t5_profile or prompt_t5_image
    prompt_clip = prompt_clip if prompt_clip is not None else prompt_t5_image
    prompt_clip_mask = prompt_clip_mask if prompt_clip_mask is not None else prompt_t5_profile

    caption_prompts = _as_prompt_list(prompt_t5_image)
    instruction_prompts = _as_prompt_list(prompt_t5_profile)
    if len(instruction_prompts) == 1 and len(caption_prompts) > 1:
        instruction_prompts = instruction_prompts * len(caption_prompts)
    if len(caption_prompts) != len(instruction_prompts):
        raise ValueError("caption and instruction prompt batch sizes must match.")

    pooled_prompt_embeds = pipeline._get_clip_prompt_embeds(
        prompt=prompt_clip,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
    )
    pooled_mask_prompt_embeds = pipeline._get_clip_prompt_embeds(
        prompt=prompt_clip_mask,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
    )

    tokenizer = pipeline.tokenizer_2
    text_encoder = pipeline.text_encoder_2
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id

    text_token_id_rows = []
    text_attention_mask_rows = []
    caption_lengths = []
    instruction_starts = []
    instruction_lengths = []
    valid_text_lengths = []
    for caption, instruction in zip(caption_prompts, instruction_prompts):
        if enable_token_attention_mask:
            caption_ids_raw = tokenizer(caption, add_special_tokens=False, truncation=False).input_ids
            instruction_ids_raw = tokenizer(instruction, add_special_tokens=False, truncation=False).input_ids
            max_payload_len = max(0, max_sequence_length - 2)
            caption_budget = min(len(caption_ids_raw), max_payload_len)
            caption_ids_raw = caption_ids_raw[:caption_budget]
            instruction_budget = max(0, max_payload_len - len(caption_ids_raw))
            instruction_ids_raw = instruction_ids_raw[:instruction_budget]

            text_token_ids = caption_ids_raw + [eos_token_id] + instruction_ids_raw + [eos_token_id]
            caption_len = len(caption_ids_raw) + 1
            instruction_start = caption_len
            instruction_len = len(instruction_ids_raw) + 1
            valid_len = len(text_token_ids)
        else:
            text_ids_raw = tokenizer(caption, add_special_tokens=False, truncation=False).input_ids
            max_payload_len = max_sequence_length - 2
            text_ids_raw = text_ids_raw[:max_payload_len]
            text_token_ids = text_ids_raw + [eos_token_id]
            caption_len = len(text_token_ids)
            instruction_start = caption_len
            instruction_len = 0
            valid_len = len(text_token_ids)
        caption_lengths.append(caption_len)
        instruction_starts.append(instruction_start)
        instruction_lengths.append(instruction_len)
        valid_text_lengths.append(valid_len)

        if len(text_token_ids) < max_sequence_length:
            text_token_ids = text_token_ids + [pad_token_id] * (max_sequence_length - len(text_token_ids))
        text_token_ids = text_token_ids[:max_sequence_length]
        text_token_id_rows.append(text_token_ids)
        text_attention_mask_rows.append(
            [1] * min(valid_len, max_sequence_length)
            + [0] * max(0, max_sequence_length - valid_len)
        )

    text_input_ids = torch.tensor(text_token_id_rows, device=device, dtype=torch.long)
    text_attention_mask = torch.tensor(
        text_attention_mask_rows,
        device=device,
        dtype=torch.long,
    )
    prompt_embeds = text_encoder(
        text_input_ids,
        attention_mask=text_attention_mask,
    )[0]
    prompt_embeds = prompt_embeds[:, :max_sequence_length]
    prompt_embeds = prompt_embeds * text_attention_mask[:, :max_sequence_length].unsqueeze(-1)
    prompt_embeds = prompt_embeds.to(dtype=pipeline.transformer.dtype, device=device)
    prompt_embeds = prompt_embeds.repeat_interleave(num_images_per_prompt, dim=0)

    dtype = pipeline.text_encoder.dtype if pipeline.text_encoder is not None else pipeline.transformer.dtype
    text_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=dtype)
    repeat_count = int(num_images_per_prompt)
    token_mask_info = {"enabled": False}
    if enable_token_attention_mask:
        token_mask_info = {
            "enabled": True,
            "mode": "caption_image_instruction_mask",
            "caption_lengths": torch.tensor(caption_lengths, device=device, dtype=torch.long).repeat_interleave(repeat_count),
            "instruction_starts": torch.tensor(instruction_starts, device=device, dtype=torch.long).repeat_interleave(repeat_count),
            "instruction_lengths": torch.tensor(instruction_lengths, device=device, dtype=torch.long).repeat_interleave(repeat_count),
            "valid_text_lengths": torch.tensor(valid_text_lengths, device=device, dtype=torch.long).repeat_interleave(repeat_count),
        }
    return prompt_embeds, pooled_prompt_embeds, pooled_mask_prompt_embeds, text_ids, token_mask_info


def activate_requested_adapters(
    transformer: FluxTransformer2DModel,
    adapters: List[Optional[str]],
):
    adapter_list = []
    for adapter in adapters:
        adapter_name = _resolve_adapter_name(adapter)
        if adapter_name is not None and adapter_name not in adapter_list:
            adapter_list.append(adapter_name)
    if adapter_list and hasattr(transformer, "set_adapter"):
        transformer.set_adapter(adapter_list)


# Read once at import; set to 0 for the original routing path when diagnosing.
SKIP_ZERO_LORA = os.environ.get("OMINI_SKIP_ZERO_LORA", "1") != "0"


def _can_skip_zero_lora(module, allow_grad=False):
    # specify_lora retains the original training graph; functional training
    # may opt in only when explicit zero gradients preserve skipped adapters.
    if not SKIP_ZERO_LORA or (torch.is_grad_enabled() and not allow_grad) or type(module) is not LoraLinear:
        return False
    if module.disable_adapters or module.merged or module.lora_variant:
        return False
    active = [a for a in module.active_adapters if a in module.lora_A]
    # PEFT casts x successively while traversing adapters. Preserve that path
    # if mixed adapter dtypes or skipped dropout could affect later adapters.
    if len({module.lora_A[a].weight.dtype for a in active}) > 1:
        return False
    if module.training and any(
        not isinstance(module.lora_dropout[a], torch.nn.Identity)
        and (not isinstance(module.lora_dropout[a], torch.nn.Dropout)
             or module.lora_dropout[a].p != 0)
        for a in active
    ):
        return False
    return True


@contextmanager
def specify_lora(lora_modules: List[BaseTunerLayer], specified_lora):
    saved = []
    try:
        for module in lora_modules:
            if not isinstance(module, BaseTunerLayer):
                continue
            scales = {a: module.scaling[a] for a in module.active_adapters if a in module.scaling}
            active = module._active_adapter
            saved.append((module, scales, active))
            for adapter in scales:
                module.scaling[adapter] = 1 if adapter == specified_lora else 0
            if _can_skip_zero_lora(module):
                # Do not call set_adapter: PEFT also toggles requires_grad there.
                # Retain the selected adapter only if it was already active.
                module._active_adapter = [a for a in module.active_adapters if a == specified_lora]
        yield
    finally:
        for module, scales, active in reversed(saved):
            module._active_adapter = active
            module.scaling.update(scales)


FUNCTIONAL_LORA = os.environ.get("OMINI_FUNCTIONAL_LORA", os.environ.get("OMINI_COMPILE_BLOCKS", "0")) != "0"


TRAIN_FUNCTIONAL_LORA = os.environ.get("OMINI_TRAIN_FUNCTIONAL_LORA", "0") == "1"


def _ready_for_routed_lora(transformer):
    # Validate outside blocks. This routine never changes a module.
    if not (TRAIN_FUNCTIONAL_LORA if torch.is_grad_enabled() else FUNCTIONAL_LORA):
        return False
    hook_names = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    if any(getattr(torch_module, "_global" + name, {}) for name in hook_names):
        return False
    for module in transformer.modules():
        if any(getattr(module, name, {}) for name in hook_names):
            return False
        if "forward" in module.__dict__ or getattr(module, "_compiled_call_impl", None) is not None:
            return False
        if isinstance(module, BaseTunerLayer) and not _can_skip_zero_lora(module, allow_grad=TRAIN_FUNCTIONAL_LORA):
            return False
    for block in transformer.transformer_blocks:
        if (type(block.norm1) is not AdaLayerNormZero or block.norm1.emb is not None
                or type(block.norm1_context) is not AdaLayerNormZero or block.norm1_context.emb is not None):
            return False
        if type(block.ff) is not FeedForward:
            return False
    if any(type(block.norm) is not AdaLayerNormZeroSingle for block in transformer.single_transformer_blocks):
        return False
    return True


class _ZeroLoRAParameterGradients(torch.autograd.Function):
    """Keep explicit zero gradients for skipped vanilla LoRA parameters."""

    @staticmethod
    def forward(ctx, value, *parameters):
        ctx.save_for_backward(*parameters)
        return value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        return (gradient, *(torch.zeros_like(p) for p in ctx.saved_tensors))


def _routed_linear(module, x, adapter):
    # Same base/selected LoRA operations and scale=1 convention. The zero
    # autograd edge preserves first-order AdamW semantics for inactive adapters
    # without executing their forward/backward matrix multiplications.
    if not isinstance(module, BaseTunerLayer):
        return module(x)
    result = module.base_layer(x)
    if adapter in module.active_adapters and adapter in module.lora_A:
        result_dtype = result.dtype
        x = module._cast_input_dtype(x, module.lora_A[adapter].weight.dtype)
        delta = module.lora_B[adapter](module.lora_A[adapter](module.lora_dropout[adapter](x)))
        result = (result + delta * 1).to(result_dtype)
    if torch.is_grad_enabled():
        skipped = tuple(p for name in module.active_adapters
                        if name != adapter and name in module.lora_A
                        for layer in (module.lora_A[name], module.lora_B[name])
                        for p in layer.parameters() if p.requires_grad)
        if skipped:
            result = _ZeroLoRAParameterGradients.apply(result, *skipped)
    return result


def _routed_norm(norm, x, emb, adapter, single=False, route=True):
    # Same diffusers 0.33 AdaLN operations; only its linear is routed explicitly.
    emb = _routed_linear(norm.linear, norm.silu(emb), adapter) if route else norm.linear(norm.silu(emb))
    parts = emb.chunk(3 if single else 6, dim=1)
    shift, scale, gate = parts[:3]
    x = exact_norm(norm.norm, x) * (1 + scale[:, None]) + shift[:, None]
    return (x, gate) if single else (x, gate, *parts[3:])


def _routed_ff(ff, x, adapter):
    for index, module in enumerate(ff.net):
        x = _routed_linear(module, x, adapter) if index == 2 else module(x)
    return x


def attn_forward(
    attn: Attention,
    hidden_states: List[torch.FloatTensor],
    adapters: List[str],
    hidden_states2: Optional[List[torch.FloatTensor]] = [],
    position_embs: Optional[List[torch.Tensor]] = None,
    group_mask: Optional[torch.Tensor] = None,
    cache_mode: Optional[str] = None,
    to_cache: Optional[List[torch.Tensor]] = None,
    cache_storage: Optional[List[torch.Tensor]] = None,
    block_idx: int = 0,
    attention_visualization: Optional[dict] = None,
    attention_storage: Optional[dict] = None,
    current_step: int = 0,
    token_attention_mask: Optional[Dict[str, Any]] = None,
    **kwargs: dict,
) -> torch.FloatTensor:
    bs, _, _ = hidden_states[0].shape
    h2_n = len(hidden_states2)
    num_dual_blocks = int(kwargs.get("num_dual_blocks", 0) or 0)

    queries, keys, values = [], [], []

    # Prepare query, key, value for each encoder hidden state (text branch)
    for i, hidden_state in enumerate(hidden_states2):
        query = attn.add_q_proj(hidden_state)
        key = attn.add_k_proj(hidden_state)
        value = attn.add_v_proj(hidden_state)

        head_dim = key.shape[-1] // attn.heads
        reshape_fn = lambda x: x.view(bs, -1, attn.heads, head_dim).transpose(1, 2)

        query, key, value = map(reshape_fn, (query, key, value))
        query, key = exact_norm(attn.norm_added_q, query), exact_norm(attn.norm_added_k, key)

        queries.append(query)
        keys.append(key)
        values.append(value)

    # Prepare query, key, value for each hidden state (image branch)
    for i, hidden_state in enumerate(hidden_states):
        if kwargs.get("_functional_lora", False):
            query = _routed_linear(attn.to_q, hidden_state, adapters[i + h2_n])
            key = _routed_linear(attn.to_k, hidden_state, adapters[i + h2_n])
            value = _routed_linear(attn.to_v, hidden_state, adapters[i + h2_n])
        else:
            with specify_lora((attn.to_q, attn.to_k, attn.to_v), adapters[i + h2_n]):
                query = attn.to_q(hidden_state)
                key = attn.to_k(hidden_state)
                value = attn.to_v(hidden_state)

        head_dim = key.shape[-1] // attn.heads
        reshape_fn = lambda x: x.view(bs, -1, attn.heads, head_dim).transpose(1, 2)

        query, key, value = map(reshape_fn, (query, key, value))
        query, key = exact_norm(attn.norm_q, query), exact_norm(attn.norm_k, key)

        queries.append(query)
        keys.append(key)
        values.append(value)

    # Apply rotary embedding
    if position_embs is not None:
        queries = [exact_rotary(q, position_embs[i]) for i, q in enumerate(queries)]
        keys = [exact_rotary(k, position_embs[i]) for i, k in enumerate(keys)]

    if cache_mode == "write":
        for i, (k, v) in enumerate(zip(keys, values)):
            if to_cache[i]:
                cache_storage[attn.cache_idx][0].append(k)
                cache_storage[attn.cache_idx][1].append(v)

    capture_attention = False
    branch_names = None
    layer_storage = None
    if attention_visualization and attention_visualization.get("enabled", False):
        capture_steps = set(attention_visualization.get("steps", []))
        average_all_layers = bool(attention_visualization.get("average_all_layers", False))
        capture_layers = attention_visualization.get("layers")
        if capture_layers is None:
            single_layer = attention_visualization.get("layer")
            capture_layers = [] if single_layer is None else [single_layer]
        capture_layers = {int(layer) for layer in capture_layers}
        capture_attention = (
            attention_storage is not None
            and (average_all_layers or (bool(capture_layers) and block_idx in capture_layers))
            and current_step in capture_steps
        )
        if capture_attention:
            layer_storage = attention_storage.setdefault(block_idx, {})
            total_branches = len(keys)
            if total_branches == 4:
                branch_names = ["text_image", "text_profile", "image", "profile"]
            elif total_branches == 3:
                branch_names = ["text", "image", "profile"]
            elif total_branches == 2:
                branch_names = ["text_image", "image"]
            else:
                branch_names = [f"branch_{idx}" for idx in range(total_branches)]

    attention_steering = kwargs.get("attention_steering") or {}

    def get_branch_names(total_branches: int) -> List[str]:
        if total_branches == 4:
            return ["text_image", "text_profile", "image", "profile"]
        if total_branches == 3:
            return ["text", "image", "profile"]
        if total_branches == 2:
            return ["text_image", "image"]
        return [f"branch_{idx}" for idx in range(total_branches)]

    def should_apply_attention_steering(query_branch_idx: int, key_indices: List[int]) -> bool:
        if not attention_steering or not attention_steering.get("enabled", False):
            return False
        if current_step not in {int(step) for step in attention_steering.get("steps", [])}:
            return False
        layers = attention_steering.get("layers")
        if layers is None:
            layer = attention_steering.get("layer")
            layers = [] if layer is None else [layer]
        if block_idx not in {int(layer) for layer in layers}:
            return False
        steering_spans = attention_steering.get("spans") or []
        if not steering_spans:
            return False
        names = get_branch_names(len(keys))
        query_name = names[query_branch_idx] if query_branch_idx < len(names) else ""
        if query_name != "profile":
            return False
        text_idx = names.index("text_profile") if "text_profile" in names else names.index("text") if "text" in names else None
        return text_idx is not None and text_idx in key_indices

    def apply_attention_steering(
        probs: torch.Tensor,
        key_indices: List[int],
        key_tensors: List[torch.Tensor],
    ) -> torch.Tensor:
        names = get_branch_names(len(keys))
        text_idx = names.index("text_profile") if "text_profile" in names else names.index("text")
        text_offset = 0
        for key_idx, key_tensor in zip(key_indices, key_tensors):
            if key_idx == text_idx:
                break
            text_offset += int(key_tensor.shape[2])

        text_len = int(keys[text_idx].shape[2])
        strength = float(attention_steering.get("strength", 0.5))
        include_background = bool(attention_steering.get("include_background", False))
        eps = torch.finfo(probs.dtype).eps
        probs = probs.clone()

        for batch_idx, sample_spans in enumerate(attention_steering.get("spans") or []):
            if batch_idx >= probs.shape[0]:
                break
            for span in sample_spans:
                if (
                    not include_background
                    and str(span.get("category", "")).strip().lower() == "everything else"
                ):
                    continue
                cat_start, cat_end = span.get("category_span", (0, 0))
                color_start, color_end = span.get("color_span", (0, 0))
                cat_start = max(0, min(int(cat_start), text_len))
                cat_end = max(cat_start, min(int(cat_end), text_len))
                color_start = max(0, min(int(color_start), text_len))
                color_end = max(color_start, min(int(color_end), text_len))
                if cat_end <= cat_start or color_end <= color_start:
                    continue

                cat_slice = slice(text_offset + cat_start, text_offset + cat_end)
                color_slice = slice(text_offset + color_start, text_offset + color_end)
                category_mass = probs[batch_idx, :, :, cat_slice].mean(dim=-1, keepdim=True)
                color_mass = probs[batch_idx, :, :, color_slice].sum(dim=-1, keepdim=True)
                mixed = (
                    (1.0 - strength) * probs[batch_idx, :, :, color_slice]
                    + strength * category_mass
                )
                mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(eps)
                probs[batch_idx, :, :, color_slice] = mixed * color_mass

        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)

    def branch_pair_visible(query_idx: int, key_idx: int) -> bool:
        layerwise_mode = str((token_attention_mask or {}).get("layerwise_mode", "")).strip().lower()
        if layerwise_mode in {
            "dual_mask_to_image",
            "dual_only_mask_to_image",
            "mask_to_image_dual_only",
        }:
            branch_names_for_layer = get_branch_names(len(keys))
            query_name = branch_names_for_layer[query_idx] if query_idx < len(branch_names_for_layer) else ""
            key_name = branch_names_for_layer[key_idx] if key_idx < len(branch_names_for_layer) else ""
            is_single_block = num_dual_blocks > 0 and int(block_idx) >= num_dual_blocks
            if is_single_block and query_name == "image" and key_name == "profile":
                return False
        if group_mask is None:
            return True
        value = group_mask[query_idx][key_idx]
        return bool(value.item()) if torch.is_tensor(value) else bool(value)

    def projected_mask_key_value_for_image(
        query_idx: int,
        key_idx: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        mask_cfg = token_attention_mask or {}
        mode = str(mask_cfg.get("mode", "")).strip().lower()
        if mode not in {"proj", "projected_mask_to_image", "gated_mask_to_image"}:
            return None
        branch_names_for_layer = get_branch_names(len(keys))
        query_name = branch_names_for_layer[query_idx] if query_idx < len(branch_names_for_layer) else ""
        key_name = branch_names_for_layer[key_idx] if key_idx < len(branch_names_for_layer) else ""
        if query_name != "image" or key_name != "profile":
            return None
        if not hasattr(attn, "mask_to_image_proj") or not hasattr(attn, "mask_to_image_alpha"):
            return None
        hidden_idx = key_idx - h2_n
        if hidden_idx < 0 or hidden_idx >= len(hidden_states):
            return None

        source_hidden = hidden_states[hidden_idx].detach()
        projected_hidden = attn.mask_to_image_proj(source_hidden)
        alpha = attn.mask_to_image_alpha.to(
            device=projected_hidden.device,
            dtype=projected_hidden.dtype,
        )

        # Use the image query adapter for projected mask K/V so this path lives
        # in the image branch space rather than the raw palette-mask branch.
        projection_adapter = adapters[query_idx] if query_idx < len(adapters) else None
        with specify_lora((attn.to_k, attn.to_v), projection_adapter):
            projected_key = attn.to_k(projected_hidden)
            projected_value = attn.to_v(projected_hidden)

        projected_key, projected_value = map(
            lambda x: x.view(bs, -1, attn.heads, head_dim).transpose(1, 2),
            (projected_key, projected_value),
        )
        projected_key = attn.norm_k(projected_key)
        if position_embs is not None:
            projected_key = apply_rotary_emb(projected_key, position_embs[key_idx])
        return projected_key, projected_value, alpha

    def token_span_tensor(name: str, default: int, device: torch.device) -> torch.Tensor:
        value = (token_attention_mask or {}).get(name)
        if value is None:
            tensor = torch.full((bs,), int(default), device=device, dtype=torch.long)
        elif torch.is_tensor(value):
            tensor = value.to(device=device, dtype=torch.long).flatten()
        else:
            tensor = torch.tensor(value, device=device, dtype=torch.long).flatten()
        if tensor.numel() == 1 and bs > 1:
            tensor = tensor.expand(bs)
        if tensor.numel() < bs:
            tensor = tensor.repeat((bs + tensor.numel() - 1) // tensor.numel())
        return tensor[:bs]

    def build_token_attn_mask(
        query_branch_idx: int,
        key_indices: List[int],
        key_tensors: List[torch.Tensor],
        query_tensor: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        mask_cfg = token_attention_mask or {}
        if not bool(mask_cfg.get("enabled", False)):
            return None
        mode = str(mask_cfg.get("mode", "")).strip().lower()
        image_no_instruction_modes = {
            "image_no_instruction",
            "block_image_instruction",
            "full_no_image_instruction",
            "no_image_instruction",
            "proj",
            "projected_mask_to_image",
            "gated_mask_to_image",
        }
        if mode not in {"caption_image_instruction_mask", "all_valid_text", *image_no_instruction_modes}:
            return None
        if len(keys) != 3:
            return None

        text_branch_idx = 0
        image_branch_idx = 1
        text_len = int(keys[text_branch_idx].shape[2])
        query_len = int(query_tensor.shape[2])
        total_key_len = sum(int(k.shape[2]) for k in key_tensors)
        visibility = torch.ones(
            (bs, query_len, total_key_len),
            device=query_tensor.device,
            dtype=torch.bool,
        )

        caption_lens = token_span_tensor("caption_lengths", text_len, query_tensor.device).clamp(0, text_len)
        instruction_starts = token_span_tensor("instruction_starts", text_len, query_tensor.device).clamp(0, text_len)
        instruction_lens = token_span_tensor("instruction_lengths", 0, query_tensor.device).clamp(0, text_len)
        valid_lens = token_span_tensor("valid_text_lengths", text_len, query_tensor.device).clamp(1, text_len)

        key_offsets = {}
        offset = 0
        for key_idx, key_tensor in zip(key_indices, key_tensors):
            key_offsets[key_idx] = (offset, offset + int(key_tensor.shape[2]))
            offset += int(key_tensor.shape[2])

        if mode in image_no_instruction_modes:
            if text_branch_idx not in key_offsets or query_branch_idx != image_branch_idx:
                return None
            text_start, text_end = key_offsets[text_branch_idx]
            key_positions = torch.arange(text_len, device=query_tensor.device).unsqueeze(0)
            instruction_ends = (instruction_starts + instruction_lens).clamp(0, text_len)
            instruction_keys = (
                (key_positions >= instruction_starts.unsqueeze(1))
                & (key_positions < instruction_ends.unsqueeze(1))
            )
            visibility[:, :, text_start:text_end] = ~instruction_keys.unsqueeze(1)
            blocked = ~visibility
            if not bool(blocked.any()):
                return None
            min_value = torch.finfo(query_tensor.dtype).min
            return torch.zeros(
                (bs, 1, query_len, total_key_len),
                device=query_tensor.device,
                dtype=query_tensor.dtype,
            ).masked_fill(blocked.unsqueeze(1), min_value)

        if text_branch_idx in key_offsets:
            text_start, text_end = key_offsets[text_branch_idx]
            visibility[:, :, text_start:text_end] = False
            key_positions = torch.arange(text_len, device=query_tensor.device).unsqueeze(0)

            if query_branch_idx == text_branch_idx:
                query_positions = torch.arange(query_len, device=query_tensor.device).unsqueeze(0)
                caption_rows = query_positions < caption_lens.unsqueeze(1)
                valid_rows = query_positions < valid_lens.unsqueeze(1)
                caption_keys = key_positions < caption_lens.unsqueeze(1)
                valid_keys = key_positions < valid_lens.unsqueeze(1)
                text_visibility = torch.where(
                    caption_rows.unsqueeze(-1),
                    caption_keys.unsqueeze(1),
                    valid_keys.unsqueeze(1),
                )
                text_visibility = torch.where(
                    valid_rows.unsqueeze(-1),
                    text_visibility,
                    valid_keys.unsqueeze(1),
                )
                if mode == "all_valid_text":
                    text_visibility = valid_keys.unsqueeze(1).expand(-1, query_len, -1)
                visibility[:, :, text_start:text_end] = text_visibility
            elif query_branch_idx == image_branch_idx:
                caption_keys = key_positions < caption_lens.unsqueeze(1)
                if mode == "all_valid_text":
                    caption_keys = key_positions < valid_lens.unsqueeze(1)
                visibility[:, :, text_start:text_end] = caption_keys.unsqueeze(1)
            else:
                valid_keys = key_positions < valid_lens.unsqueeze(1)
                visibility[:, :, text_start:text_end] = valid_keys.unsqueeze(1)

        if mode == "all_valid_text" and query_branch_idx == text_branch_idx:
            query_positions = torch.arange(query_len, device=query_tensor.device).unsqueeze(0)
            valid_rows = query_positions < valid_lens.unsqueeze(1)
            for key_idx in (1, 2):
                if key_idx in key_offsets:
                    start, end = key_offsets[key_idx]
                    visibility[:, :, start:end] = valid_rows.unsqueeze(-1)

        if query_branch_idx == text_branch_idx and image_branch_idx in key_offsets:
            image_start, image_end = key_offsets[image_branch_idx]
            visibility[:, :, image_start:image_end] = False
            query_positions = torch.arange(query_len, device=query_tensor.device).unsqueeze(0)
            valid_text_rows = query_positions < valid_lens.unsqueeze(1)
            visibility[:, :, image_start:image_end] = valid_text_rows.unsqueeze(-1)

        blocked = ~visibility
        if not bool(blocked.any()):
            return None
        min_value = torch.finfo(query_tensor.dtype).min
        return torch.zeros(
            (bs, 1, query_len, total_key_len),
            device=query_tensor.device,
            dtype=query_tensor.dtype,
        ).masked_fill(blocked.unsqueeze(1), min_value)

    def store_pairwise_attention(
        storage: dict,
        storage_key: str,
        query_tensor: torch.Tensor,
        key_tensor: torch.Tensor,
        branch_mode: str,
        query_branch_name: str,
        key_branch_name: str,
    ):
        scores = torch.matmul(query_tensor, key_tensor.transpose(-2, -1)) / (head_dim ** 0.5)
        probs = F.softmax(scores, dim=-1).float().mean(dim=1)
        payload = {
            "mode": branch_mode,
            "query_branch": query_branch_name,
            "key_branch": key_branch_name,
            "matrix": probs[0].cpu().numpy(),
            "query_segments": [
                {"name": query_branch_name, "start": 0, "end": int(probs.shape[1])}
            ],
            "key_segments": [
                {"name": key_branch_name, "start": 0, "end": int(probs.shape[2])}
            ],
        }
        if branch_mode in {"cross_query", "cross_dual"}:
            payload["query_map"] = probs.amax(dim=-1).cpu().numpy()
        if branch_mode in {"self_key", "cross_key", "cross_dual"}:
            payload["key_map"] = probs.mean(dim=1).cpu().numpy()
        storage[storage_key] = payload

    def store_visible_attention(
        storage: dict,
        storage_key: str,
        query_idx: int,
    ):
        visible_indices = [
            idx for idx in range(len(keys)) if branch_pair_visible(query_idx, idx)
        ]
        visible_keys = [keys[idx] for idx in visible_indices]
        scores = torch.matmul(
            queries[query_idx], torch.cat(visible_keys, dim=2).transpose(-2, -1)
        ) / (head_dim ** 0.5)
        probs = F.softmax(scores, dim=-1).float().mean(dim=1)

        key_segments = []
        offset = 0
        for idx in visible_indices:
            seg_len = int(keys[idx].shape[2])
            key_segments.append(
                {"name": branch_names[idx], "start": offset, "end": offset + seg_len}
            )
            offset += seg_len

        storage[storage_key] = {
            "mode": "visible",
            "query_branch": branch_names[query_idx],
            "matrix": probs[0].cpu().numpy(),
            "query_segments": [
                {
                    "name": branch_names[query_idx],
                    "start": 0,
                    "end": int(probs.shape[1]),
                }
            ],
            "key_segments": key_segments,
            "query_map": probs.amax(dim=-1).cpu().numpy(),
            "key_map": probs.mean(dim=1).cpu().numpy(),
        }

    def store_group_attention(
        storage: dict,
        storage_key: str,
        branch_indices: List[int],
    ):
        if not branch_indices:
            return

        key_segments = []
        total_key_len = 0
        for idx in branch_indices:
            seg_len = int(keys[idx].shape[2])
            key_segments.append(
                {"name": branch_names[idx], "start": total_key_len, "end": total_key_len + seg_len}
            )
            total_key_len += seg_len

        query_segments = []
        total_query_len = 0
        full_rows = []
        full_visibility_rows = []

        for query_idx in branch_indices:
            query_len = int(queries[query_idx].shape[2])
            query_segments.append(
                {
                    "name": branch_names[query_idx],
                    "start": total_query_len,
                    "end": total_query_len + query_len,
                }
            )
            total_query_len += query_len

            visible_indices = [
                key_idx for key_idx in branch_indices if branch_pair_visible(query_idx, key_idx)
            ]
            visible_keys = [keys[idx] for idx in visible_indices]
            if not visible_keys:
                full_rows.append(
                    torch.zeros(
                        bs,
                        query_len,
                        total_key_len,
                        device=queries[query_idx].device,
                        dtype=torch.float32,
                    )
                )
                full_visibility_rows.append(
                    torch.zeros(
                        query_len,
                        total_key_len,
                        device=queries[query_idx].device,
                        dtype=torch.bool,
                    )
                )
                continue

            scores = torch.matmul(
                queries[query_idx], torch.cat(visible_keys, dim=2).transpose(-2, -1)
            ) / (head_dim ** 0.5)
            probs_visible = F.softmax(scores, dim=-1).float().mean(dim=1)

            full_probs = torch.zeros(
                bs,
                query_len,
                total_key_len,
                device=probs_visible.device,
                dtype=torch.float32,
            )
            visibility_row = torch.zeros(
                query_len,
                total_key_len,
                device=probs_visible.device,
                dtype=torch.bool,
            )

            visible_offset = 0
            key_offset = 0
            for key_idx in branch_indices:
                key_len = int(keys[key_idx].shape[2])
                if key_idx in visible_indices:
                    full_probs[:, :, key_offset:key_offset + key_len] = probs_visible[
                        :, :, visible_offset:visible_offset + key_len
                    ]
                    visibility_row[:, key_offset:key_offset + key_len] = True
                    visible_offset += key_len
                key_offset += key_len

            full_rows.append(full_probs)
            full_visibility_rows.append(visibility_row)

        matrix = torch.cat(full_rows, dim=1)
        visibility_mask = torch.cat(full_visibility_rows, dim=0)
        storage[storage_key] = {
            "mode": "group",
            "matrix": matrix[0].cpu().numpy(),
            "visibility_mask": visibility_mask.cpu().numpy(),
            "query_segments": query_segments,
            "key_segments": key_segments,
        }

    if capture_attention:
        branch_idx_by_name = {name: idx for idx, name in enumerate(branch_names)}
        text_image_idx = branch_idx_by_name.get(
            "text_image", branch_idx_by_name.get("text")
        )
        text_profile_idx = branch_idx_by_name.get(
            "text_profile", branch_idx_by_name.get("text")
        )
        if "image" in branch_idx_by_name and text_image_idx is not None:
            image_idx = branch_idx_by_name["image"]
            store_group_attention(
                layer_storage,
                "image_text_group",
                [text_image_idx, image_idx],
            )
            store_visible_attention(
                layer_storage,
                "image_visible",
                image_idx,
            )
            if branch_pair_visible(image_idx, text_image_idx):
                store_pairwise_attention(
                    layer_storage,
                    "image_text_cross",
                    queries[image_idx],
                    keys[text_image_idx],
                    "cross_query",
                    branch_names[image_idx],
                    branch_names[text_image_idx],
                )
            if branch_pair_visible(image_idx, image_idx):
                store_pairwise_attention(
                    layer_storage,
                    "image_self",
                    queries[image_idx],
                    keys[image_idx],
                    "self_key",
                    branch_names[image_idx],
                    branch_names[image_idx],
                )
        if "profile" in branch_idx_by_name and text_profile_idx is not None:
            profile_idx = branch_idx_by_name["profile"]
            store_group_attention(
                layer_storage,
                "profile_text_group",
                [text_profile_idx, profile_idx],
            )
            store_visible_attention(
                layer_storage,
                "profile_visible",
                profile_idx,
            )
            if branch_pair_visible(profile_idx, text_profile_idx):
                store_pairwise_attention(
                    layer_storage,
                    "profile_text_cross",
                    queries[profile_idx],
                    keys[text_profile_idx],
                    "cross_query",
                    branch_names[profile_idx],
                    branch_names[text_profile_idx],
                )
            if branch_pair_visible(profile_idx, profile_idx):
                store_pairwise_attention(
                    layer_storage,
                    "profile_self",
                    queries[profile_idx],
                    keys[profile_idx],
                    "self_key",
                    branch_names[profile_idx],
                    branch_names[profile_idx],
                )
        if "profile" in branch_idx_by_name and "image" in branch_idx_by_name:
            profile_idx = branch_idx_by_name["profile"]
            image_idx = branch_idx_by_name["image"]
            store_group_attention(
                layer_storage,
                "profile_image_group",
                [image_idx, profile_idx],
            )
            if branch_pair_visible(profile_idx, image_idx):
                store_pairwise_attention(
                    layer_storage,
                    "profile_image_cross",
                    queries[profile_idx],
                    keys[image_idx],
                    "cross_dual",
                    branch_names[profile_idx],
                    branch_names[image_idx],
                )
        layer_storage["block_idx"] = block_idx
        layer_storage["step_idx"] = current_step

    binding_cfg = kwargs.get("attention_binding")
    binding_storage = kwargs.get("attention_binding_storage")
    if binding_cfg and binding_cfg.get("enabled", False) and binding_storage is not None:
        binding_layer = int(binding_cfg.get("layer", 17))
        if block_idx == binding_layer:
            total_branches = len(keys)
            if total_branches == 3:
                binding_branch_names = ["text", "image", "profile"]
            elif total_branches == 4:
                binding_branch_names = ["text_image", "text_profile", "image", "profile"]
            else:
                binding_branch_names = [f"branch_{idx}" for idx in range(total_branches)]
            branch_idx_by_name = {name: idx for idx, name in enumerate(binding_branch_names)}
            profile_idx = branch_idx_by_name.get("profile")
            text_idx = branch_idx_by_name.get("text", branch_idx_by_name.get("text_profile"))
            if (
                profile_idx is not None
                and text_idx is not None
                and branch_pair_visible(profile_idx, text_idx)
            ):
                scores = torch.matmul(
                    queries[profile_idx],
                    keys[text_idx].transpose(-2, -1),
                ) / (head_dim ** 0.5)
                probs = F.softmax(scores, dim=-1).mean(dim=1)
                binding_storage["profile_text_cross"] = probs
                binding_storage["layer"] = block_idx

    attn_outputs = []
    for i, query in enumerate(queries):
        keys_, values_ = [], []
        key_indices = []
        residual_projected_mask_output = None
        residual_projected_mask_alpha = None
        for j, (k, v) in enumerate(zip(keys, values)):
            if (group_mask is not None) and not branch_pair_visible(i, j):
                continue
            projected_kv = projected_mask_key_value_for_image(i, j)
            if projected_kv is not None:
                projected_k, projected_v, projected_alpha = projected_kv
                residual_projected_mask_output = F.scaled_dot_product_attention(
                    query,
                    projected_k,
                    projected_v,
                ).to(query.dtype)
                residual_projected_mask_alpha = projected_alpha
                continue
            keys_.append(k)
            values_.append(v)
            key_indices.append(j)
        if cache_mode == "read":
            keys_.extend(cache_storage[attn.cache_idx][0])
            values_.extend(cache_storage[attn.cache_idx][1])
        key_cat = torch.cat(keys_, dim=2)
        value_cat = torch.cat(values_, dim=2)
        # The cache belongs to one transformer invocation. Token spans are
        # immutable within that invocation; actual visible keys distinguish
        # layerwise attention modes. Never retain hidden states or Q/K/V here.
        mask_cache = kwargs.get("_token_attn_mask_cache")
        mask_key = (
            i, tuple(key_indices), tuple(k.shape[2] for k in keys_),
            query.shape[0], query.shape[2], query.device, query.dtype,
        )
        if mask_cache is None:
            attn_mask = build_token_attn_mask(i, key_indices, keys_, query)
        else:
            if mask_key not in mask_cache:
                mask_cache[mask_key] = build_token_attn_mask(i, key_indices, keys_, query)
            attn_mask = mask_cache[mask_key]

        if should_apply_attention_steering(i, key_indices):
            scores = torch.matmul(query, key_cat.transpose(-2, -1)) / (head_dim ** 0.5)
            if attn_mask is not None:
                scores = scores + attn_mask
            probs = F.softmax(scores, dim=-1).to(query.dtype)
            probs = apply_attention_steering(probs, key_indices, keys_)
            attn_output = torch.matmul(probs, value_cat).to(query.dtype)
        else:
            attn_output = F.scaled_dot_product_attention(
                query,
                key_cat,
                value_cat,
                attn_mask=attn_mask,
            ).to(query.dtype)
        if residual_projected_mask_output is not None:
            attn_output = attn_output + residual_projected_mask_alpha * residual_projected_mask_output
        attn_output = attn_output.transpose(1, 2).reshape(bs, -1, attn.heads * head_dim)
        attn_outputs.append(attn_output)

    # Reshape attention output to match the original hidden states
    h_out, h2_out = [], []

    for i, hidden_state in enumerate(hidden_states2):
        h2_out.append(attn.to_add_out(attn_outputs[i]))

    for i, hidden_state in enumerate(hidden_states):
        h = attn_outputs[i + h2_n]
        if getattr(attn, "to_out", None) is not None:
            if kwargs.get("_functional_lora", False):
                h = _routed_linear(attn.to_out[0], h, adapters[i + h2_n])
            else:
                with specify_lora((attn.to_out[0],), adapters[i + h2_n]):
                    h = attn.to_out[0](h)
        h_out.append(h)

    return (h_out, h2_out) if h2_n else h_out


def block_forward(
    self,
    image_hidden_states: List[torch.FloatTensor],
    text_hidden_states: List[torch.FloatTensor],
    tembs: List[torch.FloatTensor],
    adapters: List[str],
    position_embs=None,
    attn_forward=attn_forward,
    **kwargs: dict,
):
    txt_n = len(text_hidden_states)

    img_variables, txt_variables = [], []

    #AdaLN
    for i, text_h in enumerate(text_hidden_states):
        if kwargs.get("_functional_lora", False):
            txt_variables.append(_routed_norm(self.norm1_context, text_h, tembs[i], None, route=False))
        else:
            txt_variables.append(self.norm1_context(text_h, emb=tembs[i]))

    for i, image_h in enumerate(image_hidden_states):
        if kwargs.get("_functional_lora", False):
            img_variables.append(_routed_norm(self.norm1, image_h, tembs[i + txt_n], adapters[i + txt_n]))
        else:
            with specify_lora((self.norm1.linear,), adapters[i + txt_n]):
                img_variables.append(self.norm1(image_h, emb=tembs[i + txt_n]))

    # Attention.
    img_attn_output, txt_attn_output = attn_forward(
        self.attn,
        hidden_states=[each[0] for each in img_variables],
        hidden_states2=[each[0] for each in txt_variables],
        position_embs=position_embs,
        adapters=adapters,
        **kwargs,
    )

    # Gated Residual + SwiGLU FFN
    text_out = []
    for i in range(len(text_hidden_states)):
        _, gate_msa, shift_mlp, scale_mlp, gate_mlp = txt_variables[i]
        text_h = text_hidden_states[i] + txt_attn_output[i] * gate_msa.unsqueeze(1)
        norm_h = (
            exact_norm(self.norm2_context, text_h) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        )
        text_h = self.ff_context(norm_h) * gate_mlp.unsqueeze(1) + text_h
        text_out.append(clip_hidden_states(text_h))

    image_out = []
    for i in range(len(image_hidden_states)):
        _, gate_msa, shift_mlp, scale_mlp, gate_mlp = img_variables[i]
        image_h = (
            image_hidden_states[i] + img_attn_output[i] * gate_msa.unsqueeze(1)
        ).to(image_hidden_states[i].dtype)
        norm_h = exact_norm(self.norm2, image_h) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        if kwargs.get("_functional_lora", False):
            image_h = image_h + _routed_ff(self.ff, norm_h, adapters[i + txt_n]) * gate_mlp.unsqueeze(1)
        else:
            with specify_lora((self.ff.net[2],), adapters[i + txt_n]):
                image_h = image_h + self.ff(norm_h) * gate_mlp.unsqueeze(1)
        image_out.append(clip_hidden_states(image_h))
    return image_out, text_out


def single_block_forward(
    self,
    hidden_states: List[torch.FloatTensor],
    tembs: List[torch.FloatTensor],
    adapters: List[str],
    position_embs=None,
    attn_forward=attn_forward,
    **kwargs: dict,
):
    mlp_hidden_states, gates = [[None for _ in hidden_states] for _ in range(2)]

    hidden_state_norm = []
    for i, hidden_state in enumerate(hidden_states):
        if kwargs.get("_functional_lora", False):
            h_norm, gates[i] = _routed_norm(self.norm, hidden_state, tembs[i], adapters[i], single=True)
            mlp_hidden_states[i] = self.act_mlp(_routed_linear(self.proj_mlp, h_norm, adapters[i]))
        else:
            with specify_lora((self.norm.linear, self.proj_mlp), adapters[i]):
                h_norm, gates[i] = self.norm(hidden_state, emb=tembs[i])
                mlp_hidden_states[i] = self.act_mlp(self.proj_mlp(h_norm))
        hidden_state_norm.append(h_norm)

    attn_outputs = attn_forward(
        self.attn, hidden_state_norm, adapters, position_embs=position_embs, **kwargs
    )

    h_out = []
    for i in range(len(hidden_states)):
        if kwargs.get("_functional_lora", False):
            h = torch.cat([attn_outputs[i], mlp_hidden_states[i]], dim=2)
            h = gates[i].unsqueeze(1) * _routed_linear(self.proj_out, h, adapters[i]) + hidden_states[i]
            h_out.append(clip_hidden_states(h))
        else:
            with specify_lora((self.proj_out,), adapters[i]):
                h = torch.cat([attn_outputs[i], mlp_hidden_states[i]], dim=2)
                h = gates[i].unsqueeze(1) * self.proj_out(h) + hidden_states[i]
                h_out.append(clip_hidden_states(h))

    return h_out


# Preserve the original GEMMs; trade a bounded set of activations for fewer
# recomputed forwards. Set 0 to restore checkpointing for all blocks.
UNCHECKPOINT_LAST_BLOCKS = max(0, int(os.environ.get("OMINI_UNCHECKPOINT_LAST_BLOCKS", "4")))


# Only compile the existing no-grad block route. The first eager block warms
# this forward's immutable token masks; special observers/modes keep eager.
COMPILE_BLOCKS = os.environ.get("OMINI_COMPILE_BLOCKS", "0") == "1"
_COMPILED_BLOCKS = {}
_COMPILED_BLOCK_CALLS = 0
_COMPILE_OPTIONS = {
    "emulate_precision_casts": True,
    "pattern_matcher": False,
    "epilogue_fusion": False,
    "max_autotune": False,
    "triton.cudagraphs": False,
}


def _compile_compatible(transformer, kwargs, dual, single, attention):
    if torch.is_grad_enabled() or not COMPILE_BLOCKS or not kwargs.get("_functional_lora", False):
        return False
    if not next(transformer.parameters()).is_cuda:
        return False
    if (dual is not globals()["block_forward"] or single is not globals()["single_block_forward"]
            or attention is not globals()["attn_forward"]):
        return False
    if kwargs.get("cache_mode") is not None or "_token_attn_mask_cache" not in kwargs:
        return False
    if any((kwargs.get(key) or {}).get("enabled", False) for key in (
            "attention_visualization", "attention_binding", "attention_steering")):
        return False
    if any(kwargs.get(key) is not None for key in ("attention_storage", "attention_binding_storage")):
        return False
    token = kwargs.get("token_attention_mask") or {}
    if token.get("layerwise_mode"):
        return False
    return not token.get("enabled", False) or token.get("mode") in {
        "caption_image_instruction_mask", "image_no_instruction",
    }


def _run_inference_block(fn, block_kwargs):
    global _COMPILED_BLOCK_CALLS
    if not block_kwargs.get("_compile_blocks", False) or block_kwargs["block_idx"] == 0:
        return fn(**block_kwargs)
    if fn not in _COMPILED_BLOCKS:
        _COMPILED_BLOCKS[fn] = torch.compile(fn, fullgraph=True, dynamic=False, options=_COMPILE_OPTIONS)
    _COMPILED_BLOCK_CALLS += 1
    return _COMPILED_BLOCKS[fn](**block_kwargs)


def _checkpoint_block(transformer, block_idx):
    if not (torch.is_grad_enabled() and transformer.training and transformer.gradient_checkpointing):
        return False
    dual_count = len(transformer.transformer_blocks)
    single_count = len(transformer.single_transformer_blocks)
    retained = min(UNCHECKPOINT_LAST_BLOCKS, single_count)
    return block_idx < dual_count + single_count - retained


def transformer_forward_multi_output(
    transformer: FluxTransformer2DModel,
    image_features: List[torch.Tensor],
    text_features: List[torch.Tensor] = None,
    img_ids: List[torch.Tensor] = None,
    txt_ids: List[torch.Tensor] = None,
    pooled_projections: List[torch.Tensor] = None,
    timesteps: List[torch.LongTensor] = None,
    guidances: List[torch.Tensor] = None,
    adapters: List[str] = None,
    single_block_forward=single_block_forward,
    block_forward=block_forward,
    attn_forward=attn_forward,
    **kwargs: dict,
):
    self = transformer
    kwargs = dict(kwargs)
    kwargs["_functional_lora"] = _ready_for_routed_lora(self)
    if kwargs.pop("reuse_token_masks", True) and kwargs.get("cache_mode") is None:
        kwargs["_token_attn_mask_cache"] = {}
    if torch.is_tensor(kwargs.get("group_mask")):
        kwargs = dict(kwargs)
        kwargs["group_mask"] = kwargs["group_mask"].detach().cpu().tolist()
    kwargs["_compile_blocks"] = _compile_compatible(self, kwargs, block_forward, single_block_forward, attn_forward)
    txt_n = len(text_features) if text_features is not None else 0

    adapters = adapters or [None] * (txt_n + len(image_features))
    assert len(adapters) == len(timesteps)
    # Preprocess the image_features
    image_hidden_states = []
    for i, image_feature in enumerate(image_features):
        with specify_lora((self.x_embedder,), adapters[i + txt_n]):
            image_hidden_states.append(self.x_embedder(image_feature))
    # Preprocess the text_features
    text_hidden_states = []
    for text_feature in text_features:
        text_hidden_states.append(self.context_embedder(text_feature))

    assert len(timesteps) == len(image_features) + len(text_features)

    def get_temb(timestep, guidance, pooled_projection):
        timestep = timestep.to(image_hidden_states[0].dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(image_hidden_states[0].dtype) * 1000
            return self.time_text_embed(timestep, guidance, pooled_projection)
        return self.time_text_embed(timestep, pooled_projection)

    tembs = [get_temb(*each) for each in zip(timesteps, guidances, pooled_projections)]
    # Prepare position embeddings for each token
    position_embs = [self.pos_embed(each) for each in (*txt_ids, *img_ids)]
    # Prepare the gradient checkpointing kwargs
    gckpt_kwargs: Dict[str, Any] = (
        {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
    )

    block_idx = 0
    for block in self.transformer_blocks:
        block_kwargs = {
            "self": block,
            "image_hidden_states": image_hidden_states,
            "text_hidden_states": text_hidden_states,
            "tembs": tembs,
            "position_embs": position_embs,
            "adapters": adapters,
            "attn_forward": attn_forward,
            "block_idx": block_idx,
            "num_dual_blocks": len(self.transformer_blocks),
            **kwargs,
        }
        if _checkpoint_block(self, block_idx):
            image_hidden_states, text_hidden_states = torch.utils.checkpoint.checkpoint(
                block_forward, **block_kwargs, **gckpt_kwargs
            )
        else:
            image_hidden_states, text_hidden_states = _run_inference_block(block_forward, block_kwargs)
        block_idx += 1

    # combine image and text hidden states then pass through the single transformer blocks
    all_hidden_states = [*text_hidden_states, *image_hidden_states]
    for block in self.single_transformer_blocks:
        block_kwargs = {
            "self": block,
            "hidden_states": all_hidden_states,
            "tembs": tembs,
            "position_embs": position_embs,
            "adapters": adapters,
            "attn_forward": attn_forward,
            "block_idx": block_idx,
            "num_dual_blocks": len(self.transformer_blocks),
            **kwargs,
        }
        if _checkpoint_block(self, block_idx):
            all_hidden_states = torch.utils.checkpoint.checkpoint(
                single_block_forward, **block_kwargs, **gckpt_kwargs
            )
        else:
            all_hidden_states = _run_inference_block(single_block_forward, block_kwargs)
        block_idx += 1

    outputs = []
    for i in range(len(image_features)):
        branch_idx = txt_n + i
        image_hidden_state = self.norm_out(all_hidden_states[branch_idx], tembs[branch_idx])
        outputs.append(self.proj_out(image_hidden_state))

    return tuple(outputs)
