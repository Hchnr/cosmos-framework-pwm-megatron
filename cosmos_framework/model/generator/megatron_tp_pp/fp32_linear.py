# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""FP32 projections with native GEMM dimensions and sharded parameters.

For a GEMM with a sharded contraction, exchange weight tiles to partition the
output instead. Each rank then sees the complete contraction for its own output
features. Zero padding preserves the shape seen by the native FP32 GEMM.
"""

import torch
import torch.distributed as dist
from torch.nn import functional as F


def _gather_features(local, group):
    parts = [torch.empty_like(local, memory_format=torch.contiguous_format) for _ in range(group.size())]
    dist.all_gather(parts, local.contiguous(), group=group)
    return torch.cat(parts, dim=1)


def _exchange_input_for_output_shard(weight, group):
    # Input is [global output, local input]. The received tiles arrive in
    # source-rank order, which is the canonical order of their input features.
    exchanged = torch.empty_like(weight, memory_format=torch.contiguous_format)
    dist.all_to_all_single(exchanged, weight.contiguous(), group=group)
    out_width = weight.shape[0] // group.size()
    return exchanged.unflatten(0, (group.size(), out_width)).transpose(0, 1).flatten(1)


def _native_shape(shard, dim, group):
    shape = list(shard.shape)
    length = shape[dim]
    shape[dim] *= group.size()
    padded = shard.new_zeros(shape)
    padded.narrow(dim, group.rank() * length, length).copy_(shard)
    return padded


def _local_slice(full, dim, group):
    width = full.shape[dim] // group.size()
    return full.narrow(dim, group.rank() * width, width).clone(memory_format=torch.contiguous_format)


class _ReferenceLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, column, group):
        size = group.size()
        if inputs.ndim != 2 or weight.ndim != 2 or inputs.shape[1] != weight.shape[1]:
            raise ValueError("FP32 reference projection requires a matrix input and matching local weight")
        if not size > 1 or (weight.shape[1] if column else weight.shape[0]) % size:
            raise ValueError("Both feature dimensions must support equal TP slices")
        if inputs.dtype != torch.float32 or weight.dtype != torch.float32 or inputs.device != weight.device:
            raise ValueError("FP32 reference projection requires same-device FP32 inputs and weights")
        if inputs.is_cuda and (torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled()):
            raise ValueError("FP32 reference projection requires TF32 and autocast disabled")
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inputs, weight)
        ctx.column, ctx.group = column, group
        if column:
            return _local_slice(F.linear(inputs, _native_shape(weight, 0, group)), 1, group)
        full_inputs = _gather_features(inputs, group)
        local_rows = _exchange_input_for_output_shard(weight, group)
        local_output = _local_slice(F.linear(full_inputs, _native_shape(local_rows, 0, group)), 1, group)
        return _gather_features(local_output, group)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return None, None, None, None
        inputs, weight = ctx.saved_tensors
        group = ctx.group
        input_gradient = weight_gradient = None
        if ctx.column:
            if ctx.needs_input_grad[0]:
                full_gradient = _gather_features(gradient, group)
                local_columns = _exchange_input_for_output_shard(weight.T, group).T.contiguous()
                result = full_gradient @ _native_shape(local_columns, 1, group)
                input_gradient = _gather_features(_local_slice(result, 1, group), group)
            if ctx.needs_input_grad[1]:
                padded_gradient = _native_shape(gradient, 1, group)
                weight_gradient = _local_slice(padded_gradient.T @ inputs, 0, group)
        else:
            if ctx.needs_input_grad[0]:
                input_gradient = _local_slice(gradient @ _native_shape(weight, 1, group), 1, group)
            if ctx.needs_input_grad[1]:
                weight_gradient = _local_slice(gradient.T @ _native_shape(inputs, 1, group), 1, group)
        return input_gradient, weight_gradient, None, None


def fp32_reference_linear(inputs, weight, *, column, group):
    """Apply the native-shaped GEMM to this rank's real feature slice."""
    return _ReferenceLinear.apply(inputs, weight, column, group)
