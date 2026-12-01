# Derived from OminiControl. Copyright 2024 Zhenxiong Tan.
# SPDX-License-Identifier: Apache-2.0

"""Preserve eager normalization and RoPE rounding during no-grad compilation.

The fused RoPE route requires Triton FP fusion disabled before compilation.
Training uses the original differentiable module operations.
"""
from typing import Optional, List
import os

FUSE_ROTARY = os.environ.get("TRITON_DEFAULT_FP_FUSION", "1") == "0"
import torch
import torch.nn.functional as F
from diffusers.models.normalization import RMSNorm
from diffusers.models.embeddings import apply_rotary_emb

@torch.library.custom_op('omini_compile::layer_norm', mutates_args=())
def native_layer_norm(x: torch.Tensor, normalized_shape: List[int], weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    return F.layer_norm(x, normalized_shape, weight, bias, eps)

@native_layer_norm.register_fake
def _(x, normalized_shape, weight, bias, eps):
    return torch.empty_like(x, memory_format=torch.contiguous_format)

@torch.library.custom_op('omini_compile::rms_norm', mutates_args=())
def native_rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    original_dtype=x.dtype
    variance=x.to(torch.float32).pow(2).mean(-1,keepdim=True)
    x=x*torch.rsqrt(variance+eps)
    if weight is not None:
        if weight.dtype in [torch.float16,torch.bfloat16]:x=x.to(weight.dtype)
        x=x*weight
        if bias is not None:x=x+bias
    else:x=x.to(original_dtype)
    return x

@native_rms_norm.register_fake
def _(x, weight, bias, eps):
    # Execute the same stride-only fake operations; TensorIterator preserves
    # noncontiguous query layouts differently from layer_norm.
    variance=x.to(torch.float32).pow(2).mean(-1,keepdim=True)
    y=x*torch.rsqrt(variance+eps)
    if weight is not None:
        if weight.dtype in [torch.float16,torch.bfloat16]:y=y.to(weight.dtype)
        y=y*weight
        if bias is not None:y=y+bias
    else:y=y.to(x.dtype)
    return y

@torch.library.custom_op('omini_compile::rotary', mutates_args=())
def native_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return apply_rotary_emb(x,(cos,sin))

@native_rotary.register_fake
def _(x,cos,sin):
    return apply_rotary_emb(x,(cos,sin))


def exact_norm(module,x):
    if torch.compiler.is_compiling() and not torch.is_grad_enabled():
        if type(module) is torch.nn.LayerNorm:
            return native_layer_norm(x,list(module.normalized_shape),module.weight,module.bias,module.eps)
        if type(module) is RMSNorm:
            return native_rms_norm(x,module.weight,module.bias,module.eps)
    return module(x)


def exact_rotary(x,freqs):
    if torch.compiler.is_compiling() and not torch.is_grad_enabled() and not FUSE_ROTARY:
        return native_rotary(x,freqs[0],freqs[1])
    return apply_rotary_emb(x,freqs)
