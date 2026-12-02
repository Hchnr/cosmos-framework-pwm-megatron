# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Trace the first actual TP2 layer on a captured real decoder input.

Diagnostic only: each arm must pass its own trace-invariance check.  Compare
native full tensors against local TP shards; this is not training acceptance.
"""

import argparse
import copy
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel
from tp_pp_single_gpu_layer_exact import (
    exact,
    restore_rng,
    result_snapshot,
    rng_equal,
    save_rng,
    sha256,
    snapshots_equal,
)

from cosmos_framework.model.generator.megatron_tp_pp.factory import nano_layer_factory
from cosmos_framework.model.generator.megatron_tp_pp.payload import PayloadLayout
from cosmos_framework.model.generator.megatron_tp_pp.stage import PipelineStage
from cosmos_framework.model.generator.mot import small_action_tower
from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.training_backends.megatron_tp_pp.config import ModelParallelConfig
from cosmos_framework.training_backends.megatron_tp_pp.parameter_map import stage_parameter_manifest
from cosmos_framework.training_backends.megatron_tp_pp.planning import batch_fingerprint
from cosmos_framework.training_backends.megatron_tp_pp.runtime import initialize, transformer_config
from tools.analyze_tp_pp_attention_isolation import analyze
from tools.trace_tp_pp_attention_isolation import Recorder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--boundary", type=Path, required=True)
    p.add_argument("--boundary-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pad-text-kv-row", action="store_true")
    p.add_argument("--pad-video-kv-rows", action="store_true")
    p.add_argument("--action-kv-lt-helper", type=Path)
    p.add_argument("--pad-action-attention", action="store_true")
    p.add_argument("--action-o-lt-helper", type=Path)
    p.add_argument("--action-down-lt-helper", type=Path)
    p.add_argument("--text-o-output-rows", action="store_true")
    p.add_argument("--pad-text-mlp-row", action="store_true")
    p.add_argument("--text-down-fullwidth", action="store_true")
    p.add_argument("--video-o-output-rows", action="store_true")
    p.add_argument("--pad-video-mlp-rows", action="store_true")
    p.add_argument("--video-down-output-rows", action="store_true")
    p.add_argument("--video-down-column-backward", action="store_true")
    args = p.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        p.error("deterministic cuBLAS workspace required")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    if dist.get_world_size() != 2:
        raise ValueError("TP2 diagnostic requires exactly two ranks")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    topology = ModelParallelConfig(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=1,
        global_packed_microbatches_per_update=2,
        logical_data_parallel_size=2,
        reference_micro_steps_per_update=1,
    )
    initialize(topology, seed=args.seed)
    cfg = Qwen3VLTextConfig(
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
    )
    factory = nano_layer_factory(cfg)
    native = factory(0).to_empty(device="cuda")
    boundary_hash = sha256(args.boundary)
    if boundary_hash != args.boundary_sha256:
        raise ValueError("Boundary identity mismatch")
    boundary = torch.load(args.boundary, map_location="cuda", weights_only=False)
    if batch_fingerprint(boundary["native"], allow_cuda=True) != batch_fingerprint(boundary["tp"], allow_cuda=True):
        raise ValueError("Native and TP1 captured inputs differ")
    original = boundary["native"]
    keys = ("causal_seq", "full_only_seq", "action_seq")
    layout = PayloadLayout(tuple(tuple(original[key].shape) for key in keys))
    stage = PipelineStage(
        transformer_config(topology, num_layers=1, hidden_size=4096, num_attention_heads=32), factory, layout=layout
    ).to_empty(device="cuda")
    if args.pad_text_kv_row:
        # Controlled first-layer experiment only; other shapes and modules are
        # intentionally rejected rather than silently changing training math.
        def padded_forward(original):
            def forward(x):
                if tuple(x.shape) != (640, 4096):
                    raise ValueError("Pad experiment requires the characterized text shape")
                padded = torch.cat((x, x.new_zeros((1, x.shape[1]))), dim=0)
                return original(padded)[: x.shape[0]]

            return forward

        for name in ("k_proj", "v_proj"):
            module = getattr(stage.layers["0"].self_attn, name)
            module.forward = padded_forward(module.forward)
    if args.pad_video_kv_rows:
        if not args.pad_text_kv_row:
            raise ValueError("Video isolation follows the characterized text K/V boundary")

        def video_padded_forward(original):
            def forward(x):
                if tuple(x.shape) != (12, 4096):
                    raise ValueError("Video pad experiment requires the characterized shape")
                padded = torch.cat((x, x.new_zeros((181, x.shape[1]))), dim=0)
                return original(padded)[: x.shape[0]]

            return forward

        for name in ("k_proj_moe_gen", "v_proj_moe_gen"):
            module = getattr(stage.layers["0"].self_attn, name)
            module.forward = video_padded_forward(module.forward)
    helper_hashes = {}
    if args.action_kv_lt_helper:
        if not args.pad_video_kv_rows:
            raise ValueError("Action isolation follows characterized text and video K/V boundaries")
        helper_files = [
            args.action_kv_lt_helper / name for name in ("lt_api.py", "geometry.py", "lt_probe.cc", "lt_probe.so")
        ]
        helper_hashes = {str(path): sha256(path) for path in helper_files}
        sys.path.insert(0, str(args.action_kv_lt_helper))
        import lt_api

        class ReplaceForward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, original, corrected):
                ctx.set_materialize_grads(False)
                return corrected

            @staticmethod
            def backward(ctx, gradient):
                return gradient, None

        def lt_forward(module, original):
            def forward(x):
                if tuple(x.shape) != (6, 1280):
                    raise ValueError("Action LT experiment requires the characterized input shape")
                baseline = original(x)
                probe = lt_api.Probe(x, module.weight, 16, 16384)
                try:
                    if (
                        probe.metadata(0)["opaque_config_sha256"]
                        != "e90c7d48b940b65551602c4fb079c87ee489cf885d56619b340cb1d5be1a74a6"
                    ):
                        raise ValueError("cuBLASLt algorithm identity changed")
                    corrected = torch.empty((6, 512), dtype=x.dtype, device=x.device)
                    probe.run(0, corrected)
                    probe.synchronize()
                finally:
                    probe.close()
                return ReplaceForward.apply(baseline, corrected)

            return forward

        for name in ("k_proj", "v_proj"):
            module = getattr(stage.layers["0"].action_block_moe_gen_action, name)
            module.forward = lt_forward(module, module.forward)
    if args.action_down_lt_helper and not args.action_o_lt_helper:
        raise ValueError("Action down isolation follows the characterized O projection")
    if args.action_o_lt_helper:
        if not args.pad_action_attention or not args.action_kv_lt_helper:
            raise ValueError("Action row projection isolation follows attention")
        from megatron.core import parallel_state as ps
        from megatron.core.tensor_parallel.mappings import (
            copy_to_tensor_model_parallel_region,
            gather_from_tensor_model_parallel_region,
        )
        from torch.distributed.nn.functional import all_to_all

        def load_output_helper(directory, name):
            helper_files = [directory / item for item in ("lt_api.py", "geometry.py", "lt_probe.cc", "lt_probe.so")]
            helper_hashes.update({str(path): sha256(path) for path in helper_files})
            previous_geometry = sys.modules.pop("geometry", None)
            sys.path.insert(0, str(directory))
            try:
                spec = importlib.util.spec_from_file_location(name, directory / "lt_api.py")
                if spec is None or spec.loader is None:
                    raise ValueError("Cannot load action row projection helper")
                helper = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(helper)
                return helper
            finally:
                sys.path.pop(0)
                sys.modules.pop("geometry", None)
                if previous_geometry is not None:
                    sys.modules["geometry"] = previous_geometry

        group = ps.get_tensor_model_parallel_group()

        def make_output_row_forward(module, helper, local_width):
            def forward(x):
                if tuple(x.shape) != (6, local_width) or tuple(module.weight.shape) != (1280, local_width):
                    raise ValueError("Action row projection requires characterized shapes")
                full_x = copy_to_tensor_model_parallel_region(gather_from_tensor_model_parallel_region(x, group), group)
                sends = [piece.contiguous() for piece in module.weight.chunk(2, dim=0)]
                receives = [torch.empty_like(sends[0]) for _ in sends]
                full_weight = torch.cat(all_to_all(receives, sends, group=group), dim=1)
                baseline = torch.nn.functional.linear(full_x, full_weight)
                probe = helper.Probe(full_x, full_weight, 16, 16384)
                try:
                    if (
                        probe.metadata(0)["opaque_config_sha256"]
                        != "e90c7d48b940b65551602c4fb079c87ee489cf885d56619b340cb1d5be1a74a6"
                    ):
                        raise ValueError("Action row cuBLASLt algorithm identity changed")
                    corrected = torch.empty((6, 640), dtype=x.dtype, device=x.device)
                    probe.run(0, corrected)
                    probe.synchronize()
                finally:
                    probe.close()
                return gather_from_tensor_model_parallel_region(ReplaceForward.apply(baseline, corrected), group)

            return forward

        candidates = [("o_proj", args.action_o_lt_helper, 2048)]
        if args.action_down_lt_helper:
            candidates.append(("down_proj", args.action_down_lt_helper, 1920))
        for name, directory, local_width in candidates:
            module = getattr(stage.layers["0"].action_block_moe_gen_action, name)
            helper = load_output_helper(directory, "_action_" + name + "_lt_api")
            module.forward = make_output_row_forward(module, helper, local_width)
    if args.text_o_output_rows:
        if not args.action_down_lt_helper:
            raise ValueError("Text O isolation follows the characterized action down projection")
        text_module = stage.layers["0"].self_attn.o_proj

        original_text_forward = text_module.forward

        def text_output_row_forward(x):
            if tuple(x.shape) != (640, 2048) or tuple(text_module.weight.shape) != (4096, 2048):
                raise ValueError("Text O experiment requires characterized shapes")
            baseline = original_text_forward(x)
            with torch.no_grad():
                full_x = gather_from_tensor_model_parallel_region(x, group)
                sends = [piece.contiguous() for piece in text_module.weight.chunk(2, dim=0)]
                receives = [torch.empty_like(sends[0]) for _ in sends]
                full_weight = torch.cat(all_to_all(receives, sends, group=group), dim=1)
                local_output = torch.nn.functional.linear(full_x, full_weight)
                corrected = gather_from_tensor_model_parallel_region(local_output, group)
            return ReplaceForward.apply(baseline, corrected)

        text_module.forward = text_output_row_forward
    if args.pad_text_mlp_row:
        if not args.text_o_output_rows:
            raise ValueError("Text MLP isolation follows characterized text O boundary")
        for name in ("gate_proj", "up_proj"):
            module = getattr(stage.layers["0"].mlp, name)
            module.forward = padded_forward(module.forward)
    if args.text_down_fullwidth:
        if not args.pad_text_mlp_row:
            raise ValueError("Text down isolation follows characterized text MLP gate/up")
        text_down = stage.layers["0"].mlp.down_proj
        original_text_down = text_down.forward

        def text_down_forward(x):
            if tuple(x.shape) != (640, 6144) or tuple(text_down.weight.shape) != (4096, 6144):
                raise ValueError("Text down experiment requires characterized shapes")
            baseline = original_text_down(x)
            with torch.no_grad():
                full_x = gather_from_tensor_model_parallel_region(x, group)
                sends = [piece.contiguous() for piece in text_down.weight.chunk(2, dim=0)]
                receives = [torch.empty_like(sends[0]) for _ in sends]
                local_weight = torch.cat(all_to_all(receives, sends, group=group), dim=1)
                padded_weight = local_weight.new_zeros((4096, 12288))
                padded_weight[rank * 2048 : (rank + 1) * 2048].copy_(local_weight)
                padded_output = torch.nn.functional.linear(full_x, padded_weight)
                local_output = padded_output[:, rank * 2048 : (rank + 1) * 2048]
                corrected = gather_from_tensor_model_parallel_region(local_output.contiguous(), group)
            return ReplaceForward.apply(baseline, corrected)

        text_down.forward = text_down_forward
    if args.video_o_output_rows:
        if not args.text_down_fullwidth:
            raise ValueError("Video O isolation follows the characterized text down boundary")
        video_o = stage.layers["0"].self_attn.o_proj_moe_gen

        def video_o_forward(x):
            if tuple(x.shape) != (12, 2048) or tuple(video_o.weight.shape) != (4096, 2048):
                raise ValueError("Video O experiment requires characterized shapes")
            full_x = copy_to_tensor_model_parallel_region(gather_from_tensor_model_parallel_region(x, group), group)
            sends = [piece.contiguous() for piece in video_o.weight.chunk(2, dim=0)]
            receives = [torch.empty_like(sends[0]) for _ in sends]
            full_weight = torch.cat(all_to_all(receives, sends, group=group), dim=1)
            local_output = torch.nn.functional.linear(full_x, full_weight)
            return gather_from_tensor_model_parallel_region(local_output, group)

        video_o.forward = video_o_forward
    if args.pad_video_mlp_rows:
        if not args.video_o_output_rows:
            raise ValueError("Video MLP isolation follows the characterized video O boundary")

        def video_mlp_pad_forward(original):
            def forward(x):
                if tuple(x.shape) != (12, 4096):
                    raise ValueError("Video MLP pad experiment requires characterized shape")
                padded = torch.cat((x, x.new_zeros((256, x.shape[1]))), dim=0)
                return original(padded)[: x.shape[0]]

            return forward

        for name in ("gate_proj", "up_proj"):
            module = getattr(stage.layers["0"].mlp_moe_gen, name)
            module.forward = video_mlp_pad_forward(module.forward)
    if args.video_down_output_rows:
        if not args.pad_video_mlp_rows:
            raise ValueError("Video down isolation follows characterized video gate/up")
        video_down = stage.layers["0"].mlp_moe_gen.down_proj

        class VideoDownColumnBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight):
                ctx.save_for_backward(x, weight)
                full_x = gather_from_tensor_model_parallel_region(x, group)
                sends = [piece.contiguous() for piece in weight.chunk(2, dim=0)]
                receives = [torch.empty_like(sends[0]) for _ in sends]
                row_weight = torch.cat(all_to_all(receives, sends, group=group), dim=1)
                local_output = torch.nn.functional.linear(full_x, row_weight)
                return gather_from_tensor_model_parallel_region(local_output, group)

            @staticmethod
            def backward(ctx, grad_output):
                x, weight = ctx.saved_tensors
                dx = grad_output.matmul(weight) if ctx.needs_input_grad[0] else None
                dw = grad_output.transpose(0, 1).matmul(x) if ctx.needs_input_grad[1] else None
                return dx, dw

        def video_down_forward(x):
            if tuple(x.shape) != (12, 6144) or tuple(video_down.weight.shape) != (4096, 6144):
                raise ValueError("Video down experiment requires characterized shapes")
            if args.video_down_column_backward:
                return VideoDownColumnBackward.apply(x, video_down.weight)
            full_x = copy_to_tensor_model_parallel_region(gather_from_tensor_model_parallel_region(x, group), group)
            sends = [piece.contiguous() for piece in video_down.weight.chunk(2, dim=0)]
            receives = [torch.empty_like(sends[0]) for _ in sends]
            full_weight = torch.cat(all_to_all(receives, sends, group=group), dim=1)
            local_output = torch.nn.functional.linear(full_x, full_weight)
            return gather_from_tensor_model_parallel_region(local_output, group)

        video_down.forward = video_down_forward
    elif args.video_down_column_backward:
        raise ValueError("Column backward requires video down output-row experiment")
    mapping = stage_parameter_manifest(stage)
    manifest_path = args.bundle / "manifest.json"
    manifest_sha = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())["parameters"]
    source_hashes = {}
    with torch.no_grad():
        for name, parameter in native.named_parameters():
            entry = manifest["net.language_model.model.layers.0." + name]
            parts = []
            for shard in entry["shards"]:
                path = args.bundle / shard["path"]
                source_hashes[str(path)] = sha256(path)
                parts.append(torch.load(path, map_location="cpu", weights_only=False, mmap=True))
            field = "master_param" if parameter.requires_grad else "model"
            values = [part["state"][field] for part in parts]
            parameter.copy_(values[0] if entry["axis"] is None else torch.cat(values, dim=entry["axis"]))
        ref = dict(native.named_parameters())
        for name, parameter in stage.named_parameters():
            parameter.copy_(mapping[name].select(ref[name.removeprefix("layers.0.")]))
    if not all(
        exact(parameter, mapping[name].select(ref[name.removeprefix("layers.0.")]))
        for name, parameter in stage.named_parameters()
    ):
        raise ValueError("Initial TP shard differs from native")
    recorders = []
    original_attend = small_action_tower.attend
    if args.pad_action_attention and not args.action_kv_lt_helper:
        raise ValueError("Action attention isolation follows characterized action K/V")

    def candidate_attend(query, key, value, mask, **kwargs):
        if not args.pad_action_attention or tuple(query.shape) != (6, 16, 128):
            return original_attend(query, key, value, mask, **kwargs)
        if tuple(mask.shape) != (6, 658):
            raise ValueError("Action attention candidate requires the characterized mask")
        padded_query = torch.cat((query, query.new_zeros((3, *query.shape[1:]))), dim=0)
        padded_mask = torch.cat((mask, mask[:1].expand(3, -1)), dim=0)
        return original_attend(padded_query, key, value, padded_mask, **kwargs)[: query.shape[0]]

    def attend(query, key, value, mask, **kwargs):
        active = [recorder for recorder in recorders if recorder.active_layer is not None]
        if len(active) > 1:
            raise RuntimeError("Ambiguous layer recorder")
        return (
            active[0].attend(candidate_attend, query, key, value, mask, **kwargs)
            if active
            else candidate_attend(query, key, value, mask, **kwargs)
        )

    small_action_tower.attend = attend
    rng_before = save_rng()

    def run(model, parallel):
        model.zero_grad(set_to_none=True)
        pack = copy.deepcopy(original)
        for key in keys:
            pack[key] = pack[key].detach().clone().requires_grad_()
        restore_rng(rng_before)
        with sdpa_kernel(SDPBackend.MATH):
            output = layout.unpack(model({"pack": pack})) if parallel else model(pack, None, None)[0]
            loss = (output["full_only_seq"].square().mean() + output["action_seq"].square().mean()) / 2
            loss.backward()
        return result_snapshot(model, output, loss, pack), save_rng()

    native_result = None
    if rank == 0:
        plain, plain_rng = run(native, False)
        rec = Recorder(
            args.output / "native", rank=0, tp_rank=0, tp_size=1, target_forward=0, max_elements=2**63 - 1, layers=(0,)
        )
        rec.attach(native, [(0, native)])
        recorders.append(rec)
        traced, traced_rng = run(native, False)
        if not snapshots_equal(plain, traced) or not rng_equal(plain_rng, traced_rng):
            raise RuntimeError("Native trace changed calculation")
        native_result = traced
        torch.save(native_result, args.output / "native_result.pt")
    dist.barrier()
    plain, plain_rng = run(stage, True)
    rec = Recorder(
        args.output / "tp", rank=rank, tp_rank=rank, tp_size=2, target_forward=0, max_elements=2**63 - 1, layers=(0,)
    )
    rec.attach(stage, [(0, stage.layers["0"])])
    recorders.append(rec)
    traced, traced_rng = run(stage, True)
    if not snapshots_equal(plain, traced) or not rng_equal(plain_rng, traced_rng):
        raise RuntimeError(f"TP rank {rank} trace changed calculation")
    torch.save(traced, args.output / f"tp_result.rank{rank}.pt")
    if (
        sha256(manifest_path) != manifest_sha
        or sha256(args.boundary) != boundary_hash
        or any(sha256(Path(path)) != value for path, value in source_hashes.items())
        or any(sha256(Path(path)) != value for path, value in helper_hashes.items())
    ):
        raise ValueError("Source identity changed")
    (args.output / f"identity.rank{rank}.json").write_text(
        json.dumps(
            {
                "manifest": manifest_sha,
                "boundary": boundary_hash,
                "shards": source_hashes,
                "helper_hashes": helper_hashes,
                "trace_aa": True,
            },
            indent=2,
        )
        + "\n"
    )
    dist.barrier()
    if rank == 0:
        report = analyze(args.output / "native", args.output / "tp")
        forward = sorted(
            (row for row in report["rows"] if not row["kind"].endswith("dgrad")),
            key=lambda row: (row["native_event_order"], row["tp_rank"]),
        )
        report.update(
            scope="actual TP2 real layer 0; real cropped input; synthetic local loss",
            training_acceptance=False,
            first_forward_difference=next((row for row in forward if not row["bitwise_equal"]), None),
            native_trace_aa=True,
            tp_trace_aa=True,
            pad_text_kv_row=args.pad_text_kv_row,
            pad_video_kv_rows=args.pad_video_kv_rows,
            action_kv_lt=bool(args.action_kv_lt_helper),
            pad_action_attention=args.pad_action_attention,
            action_o_output_rows=bool(args.action_o_lt_helper),
            action_down_output_rows=bool(args.action_down_lt_helper),
            text_o_output_rows=args.text_o_output_rows,
            pad_text_mlp_row=args.pad_text_mlp_row,
            text_down_fullwidth=args.text_down_fullwidth,
            video_o_output_rows=args.video_o_output_rows,
            pad_video_mlp_rows=args.pad_video_mlp_rows,
            video_down_output_rows=args.video_down_output_rows,
            video_down_column_backward=args.video_down_column_backward,
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
