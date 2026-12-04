# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Native-shaped FP32 attention and shared Q/K norm gradients for TP."""

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .fp32_linear import _gather_features, _local_slice, _native_shape


def _attention_slice(q, k, v, mask, group, attend, frozen_und):
    # Native GQA only couples query heads to their corresponding K/V heads.
    # Pad complete head groups. No real head is sent to peers for attention.
    query, key, value = (_native_shape(tensor, 1, group) for tensor in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        output = attend(query, key, value, mask, backend="sdpa", frozen_und=frozen_und)
    return _local_slice(output, 1, group)


class _ReferenceAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, group, attend, frozen_und):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(q, k, v, mask)
        ctx.group = group
        ctx.attend = attend
        ctx.frozen_und = frozen_und
        return _attention_slice(q, k, v, mask, group, attend, frozen_und)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return (None,) * 7
        q, k, v, mask = ctx.saved_tensors
        # Recreate the scratch head layout so saved activations contain only
        # this rank's Q/K/V. The zero heads contribute no local gradients.
        with torch.enable_grad():
            inputs = [tensor.detach().requires_grad_() for tensor in (q, k, v)]
            output = _attention_slice(*inputs, mask, ctx.group, ctx.attend, ctx.frozen_und)
            gradients = torch.autograd.grad(output, inputs, grad_outputs=gradient)
        local = tuple(
            grad if needed else None for grad, needed in zip(gradients, ctx.needs_input_grad[:3], strict=True)
        )
        return (*local, None, None, None, None)


def fp32_reference_attention(q, k, v, mask, *, group, attend, frozen_und=False):
    if any(tensor.dtype != torch.float32 or tensor.ndim != 3 for tensor in (q, k, v)):
        raise ValueError("FP32 reference attention requires [tokens, heads, width] FP32 Q/K/V")
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise ValueError("FP32 reference attention requires a dense boolean SDPA mask")
    return _ReferenceAttention.apply(q, k, v, mask, group, attend, frozen_und)


def _rms_norm(inputs, weight, eps):
    inverse_rms = torch.rsqrt(inputs.pow(2).mean(-1, keepdim=True) + eps)
    return weight * (inputs * inverse_rms)


class _ReferenceQKNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, eps, group):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inputs, weight)
        ctx.eps, ctx.group = eps, group
        full = _rms_norm(_native_shape(inputs, 1, group), weight, eps)
        return _local_slice(full, 1, group)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return None, None, None, None
        inputs, weight = ctx.saved_tensors
        group = ctx.group
        full_inputs = _gather_features(inputs, group)
        # The native rotary/attention VJP supplies a head-major backing
        # layout. Preserve it for the shared scale's reduction over heads.
        full_gradient = _gather_features(gradient, group).transpose(0, 1).contiguous().transpose(0, 1)
        with torch.enable_grad():
            x = full_inputs.detach().requires_grad_()
            w = weight.detach().requires_grad_()
            output = _rms_norm(x, w, ctx.eps)
            dx, dw = torch.autograd.grad(output, (x, w), grad_outputs=full_gradient)
        return (
            _local_slice(dx, 1, group) if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


class FP32ReferenceQKNorm(nn.Module):
    """A shared Q/K scale whose gradient is already complete on every rank."""

    def __init__(self, source, group):
        super().__init__()
        self.weight = source.weight
        self.variance_epsilon = source.variance_epsilon
        self.group = group

    def forward(self, inputs):
        if inputs.ndim != 3 or inputs.dtype != torch.float32 or self.weight.dtype != torch.float32:
            raise ValueError("FP32 reference Q/K norm requires FP32 heads and scale")
        return _ReferenceQKNorm.apply(inputs, self.weight, self.variance_epsilon, self.group)
