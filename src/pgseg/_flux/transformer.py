# Derived from OminiControl. Copyright 2024 Zhenxiong Tan.
# SPDX-License-Identifier: Apache-2.0

import os
import torch
from typing import List, Union, Optional, Dict, Any, Tuple

from diffusers.pipelines import FluxPipeline
from diffusers.pipelines.flux.pipeline_flux import FluxTransformer2DModel
from diffusers.models.attention_processor import Attention, F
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


def build_datamaker_group_mask(device: torch.device, model_config: Dict[str, Any]) -> torch.Tensor:
    if model_config.get("branch_attention", {}).get("mode") != "logical_full_visible":
        raise ValueError("Invalid PGSeg model configuration.")
    return torch.ones((3, 3), dtype=torch.bool, device=device)


def configure_datamaker_token_visibility(token_mask_info, model_config):
    if model_config.get("branch_attention", {}).get("mode") != "logical_full_visible":
        raise ValueError("Invalid PGSeg model configuration.")
    if "valid_text_lengths" not in token_mask_info:
        raise ValueError("Valid text lengths are required.")
    return token_mask_info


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
    enable_token_attention_mask: bool = True,
):
    if not enable_token_attention_mask:
        raise ValueError("Valid text lengths are required.")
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
    valid_text_lengths = []
    for caption, instruction in zip(caption_prompts, instruction_prompts):
        caption_ids = tokenizer(caption, add_special_tokens=False, truncation=False).input_ids
        instruction_ids = tokenizer(instruction, add_special_tokens=False, truncation=False).input_ids
        max_payload_len = max(0, max_sequence_length - 2)
        caption_ids = caption_ids[:max_payload_len]
        instruction_budget = max_payload_len - len(caption_ids)
        instruction_ids = instruction_ids[:instruction_budget]

        text_token_ids = caption_ids + [eos_token_id] + instruction_ids + [eos_token_id]
        valid_len = len(text_token_ids)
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
    token_mask_info = {
        "valid_text_lengths": torch.tensor(valid_text_lengths, device=device, dtype=torch.long)
        .repeat_interleave(num_images_per_prompt),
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


def _can_skip_zero_lora(module, allow_grad=False):
    # specify_lora retains the original training graph; functional training
    # may opt in only when explicit zero gradients preserve skipped adapters.
    if (torch.is_grad_enabled() and not allow_grad) or type(module) is not LoraLinear:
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
    token_attention_mask: Optional[Dict[str, Any]] = None,
    **kwargs: dict,
) -> torch.FloatTensor:
    bs, _, _ = hidden_states[0].shape
    h2_n = len(hidden_states2)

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

    valid_text_lengths = (token_attention_mask or {}).get("valid_text_lengths")

    def build_token_attn_mask(query_branch_idx, query, total_key_len):
        if valid_text_lengths is None:
            return None
        text_len = keys[0].shape[2]
        valid_lens = valid_text_lengths.to(device=query.device, dtype=torch.long).clamp(1, text_len)
        query_len = query.shape[2]
        visibility = torch.ones((bs, query_len, total_key_len), device=query.device, dtype=torch.bool)
        key_positions = torch.arange(text_len, device=query.device).unsqueeze(0)
        valid_keys = key_positions < valid_lens.unsqueeze(1)
        visibility[:, :, :text_len] = valid_keys.unsqueeze(1)
        if query_branch_idx == 0:
            query_positions = torch.arange(query_len, device=query.device).unsqueeze(0)
            valid_rows = query_positions < valid_lens.unsqueeze(1)
            visibility[:, :, text_len:] = valid_rows.unsqueeze(-1)
        blocked = ~visibility
        if not bool(blocked.any()):
            return None
        return torch.zeros(
            (bs, 1, query_len, total_key_len), device=query.device, dtype=query.dtype,
        ).masked_fill(blocked.unsqueeze(1), torch.finfo(query.dtype).min)

    attn_outputs = []
    for i, query in enumerate(queries):
        key_cat = torch.cat(keys, dim=2)
        value_cat = torch.cat(values, dim=2)
        # Cache only masks for the current transformer invocation.
        mask_cache = kwargs.get("_token_attn_mask_cache")
        mask_key = (i, tuple(k.shape[2] for k in keys), bs, query.shape[2], query.device, query.dtype)
        if mask_cache is None:
            attn_mask = build_token_attn_mask(i, query, key_cat.shape[2])
        else:
            if mask_key not in mask_cache:
                mask_cache[mask_key] = build_token_attn_mask(i, query, key_cat.shape[2])
            attn_mask = mask_cache[mask_key]

        attn_output = F.scaled_dot_product_attention(query, key_cat, value_cat, attn_mask=attn_mask).to(query.dtype)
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


UNCHECKPOINT_LAST_BLOCKS = max(0, int(os.environ.get("OMINI_UNCHECKPOINT_LAST_BLOCKS", "4")))


# The first eager block initializes the token-mask cache for this forward pass.
COMPILE_BLOCKS = os.environ.get("OMINI_COMPILE_BLOCKS", "0") == "1"
_COMPILED_BLOCKS = {}
_COMPILE_OPTIONS = {
    "emulate_precision_casts": True,
    "pattern_matcher": False,
    "epilogue_fusion": False,
    "max_autotune": False,
    "triton.cudagraphs": False,
}


def _compile_compatible(transformer, kwargs):
    return (
        not torch.is_grad_enabled()
        and COMPILE_BLOCKS
        and kwargs["_functional_lora"]
        and next(transformer.parameters()).is_cuda
        and not kwargs["token_attention_mask"]
    )


def _run_inference_block(fn, block_kwargs):
    if not block_kwargs.get("_compile_blocks", False) or block_kwargs["block_idx"] == 0:
        return fn(**block_kwargs)
    if fn not in _COMPILED_BLOCKS:
        _COMPILED_BLOCKS[fn] = torch.compile(fn, fullgraph=True, dynamic=False, options=_COMPILE_OPTIONS)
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
    *,
    token_attention_mask: Optional[Dict[str, Any]] = None,
    group_mask: Optional[torch.Tensor] = None,
    return_dict: bool = False,
):
    self = transformer
    if return_dict:
        raise ValueError("PGSeg returns transformer outputs as a tuple.")
    if group_mask is not None and not bool(group_mask.all()):
        raise ValueError("Invalid PGSeg branch mask.")
    kwargs = {
        "_functional_lora": _ready_for_routed_lora(self),
        "_token_attn_mask_cache": {},
        "token_attention_mask": token_attention_mask,
    }
    kwargs["_compile_blocks"] = _compile_compatible(self, kwargs)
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
