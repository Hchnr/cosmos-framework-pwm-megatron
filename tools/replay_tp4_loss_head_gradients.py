# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Hold the first update's video and action head gradients fixed on TP4."""

import hashlib
import json
from contextlib import contextmanager

import torch

from tools.audit_tp4_loss_head_gradients import read_boundary


@contextmanager
def replay_loss_head_gradients(adapter, capture, slots, rank):
    modules = ("llm2vae", "llm2action")
    applied = []
    expected = {}
    for slot in range(slots):
        for module in modules:
            relative = f"forward{slot:02d}"
            _, native_grad = read_boundary(capture / "native" / relative, module, 0)
            tp_output, tp_grad = read_boundary(
                capture / "tp" / f"rank{rank}" / relative, f"output_adapter.{module}", rank
            )
            if native_grad.dtype != tp_grad.dtype or native_grad.shape != tp_grad.shape:
                raise ValueError(f"Native and TP gradients have different tensor layouts at {module}, slot {slot}")
            expected[module, slot] = (native_grad, tp_output, tp_grad)

    indices = dict.fromkeys(modules, 0)

    def watch_head(module):
        def record(_head, _args, output):
            slot = indices[module]
            indices[module] += 1
            native_grad, tp_output, tp_grad = expected[module, slot]
            if output.dtype != tp_output.dtype or output.shape != tp_output.shape:
                raise ValueError(f"TP4 forward shape or dtype changed at {module}, slot {slot}")
            if not torch.equal(output.detach().cpu(), tp_output):
                raise ValueError(f"TP4 forward output changed at {module}, slot {slot}")

            def replace(gradient):
                if gradient.dtype != tp_grad.dtype or not torch.equal(gradient.detach().cpu(), tp_grad):
                    raise ValueError(f"TP4 loss gradient changed before intervention at {module}, slot {slot}")
                # Preserve the live gradient's stride so that the replacement
                # does not also change the downstream GEMM's layout.
                result = torch.empty_strided(
                    gradient.shape, gradient.stride(), dtype=gradient.dtype, device=gradient.device
                ).copy_(native_grad)
                applied.append({"module": module, "slot": slot, "elements": gradient.numel()})
                return result

            output.register_hook(replace)

        return record

    handles = []
    try:
        for name in modules:
            handles.append(getattr(adapter, name).register_forward_hook(watch_head(name)))
        yield applied
        if sorted((item["module"], item["slot"]) for item in applied) != sorted(expected):
            raise ValueError("Replay must replace both head gradients once in every first-update microbatch")
    finally:
        for handle in handles:
            handle.remove()


def capture_identity(capture):
    verification = (capture / "trajectory_verification.json").read_bytes()
    if json.loads(verification).get("passed") is not True:
        raise ValueError("Fixed head gradients require a verified capture")
    return hashlib.sha256(verification).hexdigest()
