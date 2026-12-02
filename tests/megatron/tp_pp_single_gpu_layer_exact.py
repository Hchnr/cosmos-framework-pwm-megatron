# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exact native versus TP1 comparison for one real Nano layer on one GPU.

This is an L1/L2 isolation using synthetic packed inputs, not a full-model or
optimizer acceptance test. It fails if tracing changes either arm's output,
gradient or random state, then reports the first observed forward discrepancy.
"""

import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel
from tp_pp_source_layer_smoke import make_inputs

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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact(left, right):
    if left is None or right is None:
        return left is right
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and torch.equal(
            left.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
            right.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        )
    )


def save_rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state(state[3])


def rng_equal(left, right):
    return (
        left[0] == right[0]
        and left[1][0] == right[1][0]
        and np.array_equal(left[1][1], right[1][1])
        and left[1][2:] == right[1][2:]
        and torch.equal(left[2], right[2])
        and torch.equal(left[3], right[3])
    )


def result_snapshot(model, output, loss, input_pack):
    return {
        "outputs": {key: output[key].detach().cpu().clone() for key in ("causal_seq", "full_only_seq", "action_seq")},
        "loss": loss.detach().cpu().clone(),
        "parameter_grads": {
            name: None if parameter.grad is None else parameter.grad.detach().cpu().clone()
            for name, parameter in model.named_parameters()
        },
        "input_grads": {
            key: None if input_pack[key].grad is None else input_pack[key].grad.detach().cpu().clone()
            for key in ("causal_seq", "full_only_seq", "action_seq")
        },
    }


def snapshots_equal(left, right):
    return all(
        left[field].keys() == right[field].keys()
        and all(exact(left[field][name], right[field][name]) for name in left[field])
        for field in ("outputs", "parameter_grads", "input_grads")
    ) and exact(left["loss"], right["loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-layer", type=int, default=0, choices=range(36))
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        parser.error("Deterministic CUBLAS_WORKSPACE_CONFIG required")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(0)
    dist.init_process_group("nccl")
    topology = ModelParallelConfig(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        global_packed_microbatches_per_update=2,
        logical_data_parallel_size=2,
        reference_micro_steps_per_update=1,
    )
    initialize(topology, seed=args.seed)
    config = Qwen3VLTextConfig(
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
    )
    factory = nano_layer_factory(config)
    native = factory(0).to_empty(device="cuda")
    layout = PayloadLayout(((8, 4096), (12, 4096), (6, 1280)))
    stage = PipelineStage(
        transformer_config(topology, num_layers=1, hidden_size=4096, num_attention_heads=32), factory, layout=layout
    ).to_empty(device="cuda")
    mapping = stage_parameter_manifest(stage)
    manifest_path = args.bundle / "manifest.json"
    manifest_before = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())["parameters"]
    sources = {}
    with torch.no_grad():
        for name, parameter in native.named_parameters():
            canonical = f"net.language_model.model.layers.{args.source_layer}." + name
            entry = manifest[canonical]
            pieces = []
            for shard in entry["shards"]:
                path = args.bundle / shard["path"]
                sources[str(path)] = sha256(path)
                pieces.append(torch.load(path, map_location="cpu", weights_only=False, mmap=True))
            field = "master_param" if parameter.requires_grad else "model"
            values = [piece["state"][field] for piece in pieces]
            full = values[0] if entry["axis"] is None else torch.cat(values, dim=entry["axis"])
            parameter.copy_(full)
        native_parameters = dict(native.named_parameters())
        for name, parameter in stage.named_parameters():
            parameter.copy_(mapping[name].select(native_parameters[name.removeprefix("layers.0.")]))
    parameter_identity = all(
        exact(parameter, native_parameters[name.removeprefix("layers.0.")])
        for name, parameter in stage.named_parameters()
    )
    if not parameter_identity:
        raise ValueError("Native and TP1 parameters differ before computation")
    torch.manual_seed(args.seed + 1)
    original_pack = make_inputs(2)
    pack_hash = batch_fingerprint(original_pack, allow_cuda=True)
    input_path = args.output / "packed_input.pt"
    torch.save(original_pack, input_path)
    if batch_fingerprint(torch.load(input_path, map_location="cpu", weights_only=False)) != pack_hash:
        raise ValueError("Saved packed input differs from the actual input")
    input_file_sha256 = sha256(input_path)
    execution_rng = save_rng()
    recorders = []
    original_attend = small_action_tower.attend

    def attend(query, key, value, mask, **kwargs):
        active = [recorder for recorder in recorders if recorder.active_layer is not None]
        if len(active) > 1:
            raise RuntimeError("Ambiguous layer recorder")
        return (
            active[0].attend(original_attend, query, key, value, mask, **kwargs)
            if active
            else original_attend(query, key, value, mask, **kwargs)
        )

    small_action_tower.attend = attend

    def run(model, *, parallel):
        model.zero_grad(set_to_none=True)
        pack = copy.deepcopy(original_pack)
        for key in ("causal_seq", "full_only_seq", "action_seq"):
            pack[key] = pack[key].detach().clone().requires_grad_()
        restore_rng(execution_rng)
        with sdpa_kernel(SDPBackend.MATH):
            if parallel:
                output = layout.unpack(model({"pack": pack}))
            else:
                output = model(pack, None, None)[0]
            loss = (output["full_only_seq"].square().mean() + output["action_seq"].square().mean()) / 2
            loss.backward()
        return result_snapshot(model, output, loss, pack), save_rng()

    print("native uninstrumented forward/backward", flush=True)
    native_plain, native_rng = run(native, parallel=False)
    native_recorder = Recorder(
        args.output / "native", rank=0, tp_rank=0, tp_size=1, target_forward=0, max_elements=2**63 - 1, layers=(0,)
    )
    native_recorder.attach(native, [(0, native)])
    recorders.append(native_recorder)
    print("native traced forward/backward", flush=True)
    native_traced, native_traced_rng = run(native, parallel=False)
    native_invariant = snapshots_equal(native_plain, native_traced) and rng_equal(native_rng, native_traced_rng)
    if not native_invariant:
        raise RuntimeError("Native trace changed outputs, gradients or RNG")
    print("TP1 uninstrumented forward/backward", flush=True)
    tp_plain, tp_rng = run(stage, parallel=True)
    tp_recorder = Recorder(
        args.output / "tp", rank=0, tp_rank=0, tp_size=1, target_forward=0, max_elements=2**63 - 1, layers=(0,)
    )
    tp_recorder.attach(stage, [(0, stage.layers["0"])])
    recorders.append(tp_recorder)
    print("TP1 traced forward/backward", flush=True)
    tp_traced, tp_traced_rng = run(stage, parallel=True)
    tp_invariant = snapshots_equal(tp_plain, tp_traced) and rng_equal(tp_rng, tp_traced_rng)
    if not tp_invariant:
        raise RuntimeError("TP1 trace changed outputs, gradients or RNG")
    if (
        sha256(manifest_path) != manifest_before
        or sha256(input_path) != input_file_sha256
        or batch_fingerprint(original_pack, allow_cuda=True) != pack_hash
        or any(sha256(Path(path)) != digest for path, digest in sources.items())
    ):
        raise RuntimeError("Layer source files changed during the diagnostic")
    comparison = analyze(args.output / "native", args.output / "tp")
    forward = [row for row in comparison["rows"] if not row["kind"].endswith("dgrad")]
    forward.sort(key=lambda row: (row["native_event_order"], row["tp_rank"]))
    first = next((row for row in forward if not row["bitwise_equal"]), None)
    parameter_gradients = []
    for name, value in native_traced["parameter_grads"].items():
        parameter_gradients.append(
            {"name": name, "bitwise_equal": exact(value, tp_traced["parameter_grads"]["layers.0." + name])}
        )
    report = {
        "scope": "one real Nano decoder layer, synthetic packed inputs, TP1/PP1; no optimizer or full-model acceptance",
        "source_layer": args.source_layer,
        "instantiated_layer_index": 0,
        "seed": args.seed,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "input_fingerprint_v3_full": pack_hash,
        "input_file_sha256": input_file_sha256,
        "source_manifest_sha256": manifest_before,
        "source_shard_sha256": sources,
        "initial_parameters_exact": parameter_identity,
        "native_trace_invariant": native_invariant,
        "tp_trace_invariant": tp_invariant,
        "native_tp_rng_after_exact": rng_equal(native_traced_rng, tp_traced_rng),
        "first_observed_forward_difference": first,
        "output_exact": {
            key: exact(native_traced["outputs"][key], tp_traced["outputs"][key]) for key in native_traced["outputs"]
        },
        "loss_exact": exact(native_traced["loss"], tp_traced["loss"]),
        "parameter_gradient_checks": parameter_gradients,
        "trace": comparison,
        "full_model_acceptance": False,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    dist.destroy_process_group()
    if first or not all(row["bitwise_equal"] for row in parameter_gradients) or not report["loss_exact"]:
        raise SystemExit("TP1 layer is not bitwise equal; inspect report.json")


if __name__ == "__main__":
    main()
