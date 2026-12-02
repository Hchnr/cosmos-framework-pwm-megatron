# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compare native decoder input boundary to production TP1 first-stage adapter.

Uses a cropped prepared training batch and actual canonical input parameters.
Stops native execution before decoder layer 0; this is not training acceptance.
"""

import argparse
import copy
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.distributed as dist
from tp_pp_full_source_math import configuration
from tp_pp_real_rf_crop import full_text_rf_crop, move_batch
from tp_pp_single_gpu_layer_exact import exact, restore_rng, rng_equal, save_rng, sha256

from cosmos_framework.model.generator.megatron_tp_pp.io import FirstStageInputs
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetwork
from cosmos_framework.training_backends.megatron_tp_pp.config import ModelParallelConfig
from cosmos_framework.training_backends.megatron_tp_pp.planning import batch_fingerprint
from cosmos_framework.training_backends.megatron_tp_pp.runtime import initialize, transformer_config
from cosmos_framework.utils.lazy_config import instantiate
from cosmos_framework.utils.misc import set_random_seed


class Capture(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--toml", required=True, type=Path)
    parser.add_argument("--prepared-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--upstream-sha256", required=True)
    parser.add_argument("--upstream-report", required=True, type=Path)
    parser.add_argument("--upstream-report-sha256", required=True)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        parser.error("deterministic CUBLAS_WORKSPACE_CONFIG required")
    args.output.mkdir(parents=True, exist_ok=False)
    set_random_seed(args.seed)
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
    config, instance, language, network = configuration(args.toml, attention_backend="sdpa")
    input_paths = [args.prepared_dir / f"rank{rank}.micro0.pt" for rank in (0, 1)]
    input_hashes = {str(path): sha256(path) for path in input_paths}
    inputs = [full_text_rf_crop(path) for path in input_paths]
    maximum_text = max(batch["packed_sequence"].text_ids.numel() for batch in inputs)
    network.fixed_und_tokens = ((maximum_text + 127) // 128) * 128
    with torch.device("meta"):
        reference = Cosmos3VFMNetwork(instantiate(instance), network)
    # The forward hook stops execution before the placeholder is called.  This
    # avoids allocating the decoder while preserving the actual input path.
    reference.language_model.model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    reference = reference.float().to_empty(device="cuda")
    reference.language_model.model.rotary_emb.init_weights(buffer_device=torch.device("cuda"))
    for embedder in (reference.time_embedder, reference.action_time_embedder):
        embedder._timestep_frequencies = embedder._build_timestep_frequencies(
            embedder.frequency_embedding_size, max_period=10000, device="cuda"
        )
    adapter = (
        FirstStageInputs(
            network, language, transformer_config(topology, num_layers=1, hidden_size=4096, num_attention_heads=32)
        )
        .float()
        .to_empty(device="cuda")
    )
    manifest_path = args.bundle / "manifest.json"
    manifest_hash = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())["parameters"]
    shards = {}
    ref_state, adapter_state = reference.state_dict(), adapter.state_dict()
    with torch.no_grad():
        for name, target in ref_state.items():
            if name.startswith("action_normalization."):
                continue
            key = "net." + name
            if key not in manifest:
                raise ValueError(f"Missing native source {key}")
            entry = manifest[key]
            pieces = []
            for shard in entry["shards"]:
                path = args.bundle / shard["path"]
                shards[str(path)] = sha256(path)
                pieces.append(torch.load(path, map_location="cpu", weights_only=False, mmap=True))
            field = "master_param" if entry["optimizer_fields"] else "model"
            values = [piece["state"][field] for piece in pieces]
            target.copy_(values[0] if entry["axis"] is None else torch.cat(values, dim=entry["axis"]))
        for name, target in adapter_state.items():
            if name.startswith("action_normalization."):
                continue
            target.copy_(ref_state[name])
    for name, parameter in reference.named_parameters():
        parameter.requires_grad_(bool(manifest["net." + name]["optimizer_fields"]))
    reference.action_normalization.reset_contract()
    adapter.action_normalization.reset_contract()
    captured = []

    def stop(module, inputs):
        captured.append(inputs[0])
        raise Capture()

    reference.language_model.model.layers[0].register_forward_pre_hook(stop)
    if sha256(args.upstream) != args.upstream_sha256 or sha256(args.upstream_report) != args.upstream_report_sha256:
        raise ValueError("Upstream gradient artifact or report identity mismatch")
    upstream_report = json.loads(args.upstream_report.read_text())
    if (
        not upstream_report.get("completed")
        or upstream_report.get("decoder_input_gradient_sha256") != args.upstream_sha256
        or upstream_report.get("source_manifest_sha256") != manifest_hash
    ):
        raise ValueError("Upstream report does not bind gradient and source")
    upstream = torch.load(args.upstream, map_location="cuda", weights_only=False)
    rows = []
    for rank, batch in enumerate(inputs[:1]):
        batch = move_batch(copy.deepcopy(batch), "cuda")
        before = save_rng()
        restore_rng(before)
        try:
            reference(copy.deepcopy(batch["packed_sequence"]))
        except Capture:
            pass
        else:
            raise RuntimeError("native first-layer boundary was not reached")
        expected = captured.pop()
        active = [
            key
            for key in ("causal_seq", "full_only_seq", "action_seq")
            if upstream[key] is not None and expected[key].requires_grad
        ]
        torch.autograd.backward(tuple(expected[key] for key in active), tuple(upstream[key] for key in active))
        ref_rng = save_rng()
        ref_grads = {
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in reference.named_parameters()
            if name in dict(adapter.named_parameters())
        }
        restore_rng(before)
        actual = adapter(copy.deepcopy(batch))
        actual.pop("pipeline_context")
        tp_active = [
            key
            for key in ("causal_seq", "full_only_seq", "action_seq")
            if upstream[key] is not None and actual[key].requires_grad
        ]
        if active != tp_active:
            raise ValueError("Input stream gradient usage differs")
        torch.autograd.backward(tuple(actual[key] for key in tp_active), tuple(upstream[key] for key in tp_active))
        tp_rng = save_rng()
        tp_grads = {
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in adapter.named_parameters()
        }
        if ref_grads.keys() != tp_grads.keys():
            raise ValueError("Input adapter parameter coverage differs")
        gradient_exact = {name: exact(value, tp_grads[name]) for name, value in ref_grads.items()}
        input_path = args.output / f"rank{rank}.boundary.pt"
        torch.save({"native": expected, "tp": actual, "native_grads": ref_grads, "tp_grads": tp_grads}, input_path)
        if batch_fingerprint(expected, allow_cuda=True) != upstream_report["input_fingerprint_v3_full"]:
            raise ValueError("Input adapter output differs from upstream decoder input")
        keys_equal = expected.keys() == actual.keys()
        stream_exact = {key: exact(expected[key], actual[key]) for key in ("causal_seq", "full_only_seq", "action_seq")}
        rows.append(
            {
                "rank": rank,
                "keys_equal": keys_equal,
                "streams_exact": stream_exact,
                "native_fingerprint": batch_fingerprint(expected, allow_cuda=True),
                "tp_fingerprint": batch_fingerprint(actual, allow_cuda=True),
                "rng_after_exact": rng_equal(ref_rng, tp_rng),
                "parameter_gradient_exact": gradient_exact,
                "artifact_sha256": sha256(input_path),
            }
        )
    report = {
        "scope": "cropped real prepared batch; native vs TP1 first-stage forward and VJP",
        "training_acceptance": False,
        "upstream_sha256": args.upstream_sha256,
        "upstream_report_sha256": args.upstream_report_sha256,
        "seed": args.seed,
        "inputs_sha256": input_hashes,
        "manifest_sha256": manifest_hash,
        "source_shard_sha256": shards,
        "rows": rows,
        "source_postcheck_passed": sha256(manifest_path) == manifest_hash
        and all(sha256(Path(path)) == digest for path, digest in shards.items())
        and all(sha256(Path(path)) == digest for path, digest in input_hashes.items())
        and sha256(args.upstream) == args.upstream_sha256
        and sha256(args.upstream_report) == args.upstream_report_sha256,
    }
    report["passed"] = report["source_postcheck_passed"] and all(
        row["keys_equal"]
        and all(row["streams_exact"].values())
        and row["native_fingerprint"] == row["tp_fingerprint"]
        and row["rng_after_exact"]
        and all(row["parameter_gradient_exact"].values())
        for row in rows
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()
    if not report["passed"]:
        raise SystemExit("First-stage boundary differs; inspect report and captured tensors")


if __name__ == "__main__":
    main()
