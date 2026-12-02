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

from cosmos_framework.data.generator.sequence_packing.runtime import from_all_seq
from cosmos_framework.model.generator.megatron_tp_pp.io import FirstStageInputs, LastStageOutputs
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetwork
from cosmos_framework.model.generator.mot.small_action_tower import compact_pack, expand_pack
from cosmos_framework.training_backends.megatron_tp_pp.config import ModelParallelConfig
from cosmos_framework.training_backends.megatron_tp_pp.planning import batch_fingerprint
from cosmos_framework.training_backends.megatron_tp_pp.preparation import GenerationLoss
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
    parser.add_argument("--terminal-pack", required=True, type=Path)
    parser.add_argument("--terminal-sha256", required=True)
    parser.add_argument("--terminal-report", required=True, type=Path)
    parser.add_argument("--terminal-report-sha256", required=True)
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
    input_hashes = {str(path): sha256(path) for base in input_paths for path in (base, base.with_suffix(".loss.pt"))}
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
    last = (
        LastStageOutputs(
            network, language, transformer_config(topology, num_layers=1, hidden_size=4096, num_attention_heads=32)
        )
        .float()
        .to_empty(device="cuda")
    )
    with torch.no_grad():
        for name, target in last.state_dict().items():
            target.copy_(ref_state[name])
    if sha256(args.terminal_pack) != args.terminal_sha256:
        raise ValueError("Terminal pack identity mismatch")
    if sha256(args.terminal_report) != args.terminal_report_sha256:
        raise ValueError("Terminal report identity mismatch")
    terminal_report = json.loads(args.terminal_report.read_text())
    if (
        not terminal_report.get("completed")
        or terminal_report.get("terminal_pack_sha256") != args.terminal_sha256
        or terminal_report.get("source_manifest_sha256") != manifest_hash
    ):
        raise ValueError("Terminal pack lacks a completed report for this source manifest")
    terminal = torch.load(args.terminal_pack, map_location="cuda", weights_only=False)
    inputs = inputs[:1]
    loss_module = GenerationLoss(config.model.config)
    rows = []
    streams = ("causal_seq", "full_only_seq", "action_seq")
    for slot, original in enumerate(inputs):
        batch = move_batch(copy.deepcopy(original), "cuda")
        if config.model.config.rectified_flow_training_config.sample_level_loss_averaging:
            batch["weight"] = 1.0
        io_batch = copy.deepcopy(batch)
        with torch.no_grad():
            prepared_pack = adapter(io_batch)
            observed_input = {key: value for key, value in prepared_pack.items() if key != "pipeline_context"}
            if batch_fingerprint(observed_input, allow_cuda=True) != terminal_report["input_fingerprint_v3_full"]:
                raise ValueError("Terminal run and current prepared input do not match")
            terminal_metadata = {key: value for key, value in terminal.items() if key not in streams}
            observed_metadata = {key: value for key, value in observed_input.items() if key not in streams}
            if batch_fingerprint(terminal_metadata, allow_cuda=True) != batch_fingerprint(
                observed_metadata, allow_cuda=True
            ):
                raise ValueError("Terminal metadata changed relative to decoder input")
            native_prepared = reference.prepare_decoder_inputs(copy.deepcopy(batch["packed_sequence"]))
            source_pack = native_prepared["input_pack"]
            positions = native_prepared["position_ids"]
            cos, sin = reference.language_model.model.rotary_emb(
                source_pack["full_only_seq"], positions.unsqueeze(0) if positions.ndim == 1 else positions.unsqueeze(1)
            )
            rope = tuple(from_all_seq(t.squeeze(0), source_pack) for t in (cos, sin))
            capacities = (
                (
                    network.fixed_und_tokens,
                    network.fixed_gen_tokens - network.fixed_action_tokens,
                    network.fixed_action_tokens,
                )
                if network.fixed_sequence_length_enabled
                else None
            )
            native_compact = compact_pack(
                source_pack,
                rope,
                positions,
                adapter.shape,
                fixed_lengths=capacities,
                attention_backend=network.action_tower_attention_backend,
                und_short_tokens=network.action_tower_und_short_tokens,
            )
            native_metadata = {
                key: value
                for key, value in native_compact.items()
                if key
                not in (
                    "causal_seq",
                    "full_only_seq",
                    "action_seq",
                    "_small_masks",
                    "_small_rope",
                    "_small_action_rope",
                )
            }
            native_network = {
                key: native_prepared[key] for key in ("original_latent_shapes", "sequence_shard_parallel_dims")
            }
            metadata_equal = batch_fingerprint(native_metadata, allow_cuda=True) == batch_fingerprint(
                io_batch["restore_metadata"], allow_cuda=True
            )
            network_equal = batch_fingerprint(native_network, allow_cuda=True) == batch_fingerprint(
                io_batch["prepared_network"], allow_cuda=True
            )
            if not metadata_equal or not network_equal:
                raise ValueError("Native and TP restoration metadata differ")
            for key in streams:
                prepared_pack[key] = terminal[key]
        results = []
        initial_rng = save_rng()
        for parallel in (False, True):
            reference.zero_grad(set_to_none=True)
            last.zero_grad(set_to_none=True)
            local = copy.deepcopy(prepared_pack)
            for key in streams:
                local[key] = local[key].detach().clone().requires_grad_()
            incoming = {key: local[key] for key in streams}
            restore_rng(initial_rng)
            if parallel:
                output = last(local, io_batch)
            else:
                native_pack = expand_pack({**native_metadata, **local}, reference.language_model.model)
                output = reference.decode_decoder_outputs(batch["packed_sequence"], native_pack, {}, native_network)
            loss, _ = loss_module(output, batch)
            loss.backward()
            model = last if parallel else reference
            head_names = dict(last.named_parameters())
            params = dict(model.named_parameters())
            results.append(
                {
                    "output": output,
                    "loss": loss.detach().clone(),
                    "inputs": {key: incoming[key].grad for key in streams},
                    "parameter_grads": {
                        name: None if params[name].grad is None else params[name].grad.detach().clone()
                        for name in head_names
                    },
                    "rng": save_rng(),
                }
            )
        a, b = results

        def flatten_output(output):
            return {
                f"{key}.{index}": value
                for key in ("preds_vision", "preds_action")
                for index, value in enumerate(output[key])
            }

        left, right = flatten_output(a["output"]), flatten_output(b["output"])
        checks = {name: exact(value, right[name]) for name, value in left.items()}
        checks["last_hidden_state"] = exact(a["output"]["last_hidden_state"], b["output"]["last_hidden_state"])
        row = {
            "slot": slot,
            "restore_metadata_equal": metadata_equal,
            "prepared_network_equal": network_equal,
            "prediction_exact": checks,
            "loss_exact": exact(a["loss"], b["loss"]),
            "input_grad_exact": {key: exact(a["inputs"][key], b["inputs"][key]) for key in streams},
            "parameter_grad_exact": {
                name: exact(value, b["parameter_grads"][name]) for name, value in a["parameter_grads"].items()
            },
            "rng_after_exact": rng_equal(a["rng"], b["rng"]),
        }
        path = args.output / f"slot{slot}.pt"
        torch.save(
            {"native": {k: v for k, v in a.items() if k != "rng"}, "tp": {k: v for k, v in b.items() if k != "rng"}},
            path,
        )
        row["artifact_sha256"] = sha256(path)
        rows.append(row)
    report = {
        "scope": "real RF loss and output heads on streamed 36-layer terminal activations, TP1",
        "terminal_sha256": args.terminal_sha256,
        "terminal_report_sha256": args.terminal_report_sha256,
        "rows": rows,
        "training_acceptance": False,
        "source_manifest_sha256": manifest_hash,
        "source_shard_sha256": shards,
        "inputs_sha256": input_hashes,
        "source_postcheck_passed": sha256(args.terminal_report) == args.terminal_report_sha256
        and sha256(args.terminal_pack) == args.terminal_sha256
        and sha256(manifest_path) == manifest_hash
        and all(sha256(Path(path)) == value for path, value in shards.items())
        and all(sha256(Path(path)) == value for path, value in input_hashes.items()),
    }
    report["passed"] = report["source_postcheck_passed"] and all(
        all(row["prediction_exact"].values())
        and row["loss_exact"]
        and all(row["input_grad_exact"].values())
        and all(row["parameter_grad_exact"].values())
        and row["rng_after_exact"]
        for row in rows
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()
    if not report["passed"]:
        raise SystemExit("Output-head/loss boundary differs; inspect report")


if __name__ == "__main__":
    main()
