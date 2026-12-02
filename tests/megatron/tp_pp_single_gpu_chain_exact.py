# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Stream real decoder layers to compare TP1 and native forward and backward.

This exercises the decoder layer chain with fixed synthetic packed input, not
input/output adapters, the production schedule, an optimizer, or real data.
The one-layer instances are reloaded between boundaries to bound GPU memory.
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
from tp_pp_single_gpu_layer_exact import exact, restore_rng, rng_equal, save_rng, sha256
from tp_pp_source_layer_smoke import make_inputs

from cosmos_framework.model.generator.megatron_tp_pp.factory import nano_layer_factory
from cosmos_framework.model.generator.megatron_tp_pp.layers import parallelize_layer
from cosmos_framework.model.generator.megatron_tp_pp.payload import PayloadLayout
from cosmos_framework.model.generator.megatron_tp_pp.stage import PipelineStage
from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.training_backends.megatron_tp_pp.config import ModelParallelConfig
from cosmos_framework.training_backends.megatron_tp_pp.parameter_map import stage_parameter_manifest
from cosmos_framework.training_backends.megatron_tp_pp.planning import batch_fingerprint
from cosmos_framework.training_backends.megatron_tp_pp.runtime import initialize, transformer_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--layers", type=int, default=36, choices=range(1, 37))
    p.add_argument("--verify-monolithic", action="store_true")
    p.add_argument("--boundary-file", type=Path)
    p.add_argument("--boundary-sha256")
    p.add_argument("--upstream-file", type=Path)
    p.add_argument("--upstream-sha256")
    p.add_argument("--upstream-report", type=Path)
    p.add_argument("--upstream-report-sha256")
    p.add_argument("--upstream-terminal-report", type=Path)
    args = p.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        p.error("Deterministic CUBLAS_WORKSPACE_CONFIG required")
    if bool(args.boundary_file) != bool(args.boundary_sha256):
        p.error("Boundary file and its expected SHA-256 must be supplied together")
    if any(
        (
            args.upstream_file,
            args.upstream_sha256,
            args.upstream_report,
            args.upstream_report_sha256,
            args.upstream_terminal_report,
        )
    ) and not all(
        (
            args.upstream_file,
            args.upstream_sha256,
            args.upstream_report,
            args.upstream_report_sha256,
            args.upstream_terminal_report,
        )
    ):
        p.error("Upstream artifact and report paths and SHA-256 values must all be supplied")
    if args.upstream_file and (args.layers != 36 or args.verify_monolithic or not args.boundary_file):
        p.error("Real-loss upstream requires 36 layers and an identified boundary")
    if args.verify_monolithic and args.layers > 2:
        p.error("Monolithic control is limited to two layers")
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
    layout = PayloadLayout(((8, 4096), (12, 4096), (6, 1280)))
    stage = PipelineStage(
        transformer_config(topology, num_layers=1, hidden_size=4096, num_attention_heads=32), factory, layout=layout
    ).to_empty(device="cuda")
    tp = stage.layers["0"]
    mapping = stage_parameter_manifest(stage)
    manifest_path = args.bundle / "manifest.json"
    manifest_hash = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())["parameters"]
    source_hashes = {}
    native_parameters = dict(native.named_parameters())
    tp_parameters = dict(stage.named_parameters())
    keys = layout.keys
    report = {
        "scope": "streamed decoder chain only; synthetic input; no adapters, production schedule, or optimizer",
        "layers_requested": args.layers,
        "seed": args.seed,
        "source_manifest_sha256": manifest_hash,
        "forward": [],
        "backward": [],
        "training_acceptance": False,
    }

    def publish():
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def load_layer(index):
        nonlocal native, tp, mapping, native_parameters, tp_parameters
        native = factory(index).to_empty(device="cuda")
        stage.layers["0"] = parallelize_layer(factory(index), stage.config, 0, 1).to_empty(device="cuda")
        tp = stage.layers["0"]
        mapping = stage_parameter_manifest(stage)
        native_parameters = dict(native.named_parameters())
        tp_parameters = dict(stage.named_parameters())
        with torch.no_grad():
            for name, param in native_parameters.items():
                entry = manifest[f"net.language_model.model.layers.{index}." + name]
                pieces = []
                for shard in entry["shards"]:
                    path = args.bundle / shard["path"]
                    digest = sha256(path)
                    if str(path) in source_hashes and source_hashes[str(path)] != digest:
                        raise ValueError(f"Source shard changed: {path}")
                    source_hashes[str(path)] = digest
                    pieces.append(torch.load(path, map_location="cpu", weights_only=False, mmap=True))
                field = "master_param" if param.requires_grad else "model"
                values = [piece["state"][field] for piece in pieces]
                param.copy_(values[0] if entry["axis"] is None else torch.cat(values, dim=entry["axis"]))
            for name, param in tp_parameters.items():
                param.copy_(mapping[name].select(native_parameters[name.removeprefix("layers.0.")]))
        if not all(
            exact(param, native_parameters[name.removeprefix("layers.0.")]) for name, param in tp_parameters.items()
        ):
            raise ValueError(f"Initial parameters differ at layer {index}")

    torch.manual_seed(args.seed + 1)
    if args.boundary_file:
        if sha256(args.boundary_file) != args.boundary_sha256:
            raise ValueError("Captured boundary file identity mismatch")
        captured = torch.load(args.boundary_file, map_location="cuda", weights_only=False)
        if batch_fingerprint(captured["native"], allow_cuda=True) != batch_fingerprint(captured["tp"], allow_cuda=True):
            raise ValueError("Captured native and TP input boundaries differ")
        pack = captured["native"]
        report["scope"] = (
            "streamed decoder chain with cropped real prepared input; synthetic terminal loss; no adapters, production schedule, or optimizer"
        )
        report["boundary_file_sha256"] = args.boundary_sha256
    else:
        pack = make_inputs(2)
    torch.save(pack, args.output / "input.pt")
    report["input_fingerprint_v3_full"] = batch_fingerprint(pack, allow_cuda=True)
    report["input_sha256"] = sha256(args.output / "input.pt")
    boundary = []
    native_gradient_hashes = {}

    def tensor_hash(value):
        if value is None:
            return None
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    with sdpa_kernel(SDPBackend.MATH):
        for index in range(args.layers):
            load_layer(index)
            state = save_rng()
            boundary.append((copy.deepcopy(pack), state))
            with torch.no_grad():
                restore_rng(state)
                expected = native(copy.deepcopy(pack), None, None)[0]
                nrng = save_rng()
                restore_rng(state)
                actual = tp(copy.deepcopy(pack), None, None)[0]
                trng = save_rng()
            comparisons = {key: exact(expected[key], actual[key]) for key in keys}
            row = {
                "layer": index,
                "streams_exact": comparisons,
                "rng_after_exact": rng_equal(nrng, trng),
                "native_pack_fingerprint": batch_fingerprint(expected, allow_cuda=True),
                "tp_pack_fingerprint": batch_fingerprint(actual, allow_cuda=True),
            }
            report["forward"].append(row)
            publish()
            print(
                json.dumps({"forward": index, "exact": all(comparisons.values()) and row["rng_after_exact"]}),
                flush=True,
            )
            if (
                not all(comparisons.values())
                or not row["rng_after_exact"]
                or row["native_pack_fingerprint"] != row["tp_pack_fingerprint"]
            ):
                torch.save(
                    {"input": pack, "native": expected, "tp": actual, "rng_before": state},
                    args.output / f"forward_mismatch_layer{index}.pt",
                )
                report["first_failed_boundary"] = f"forward layer {index}"
                publish()
                break
            pack = expected
        else:
            terminal_path = args.output / "terminal_pack.pt"
            torch.save(pack, terminal_path)
            report["terminal_pack_sha256"] = sha256(terminal_path)
            report["terminal_pack_fingerprint"] = batch_fingerprint(pack, allow_cuda=True)
            publish()
            if args.upstream_file:
                if (
                    sha256(args.upstream_file) != args.upstream_sha256
                    or sha256(args.upstream_report) != args.upstream_report_sha256
                ):
                    raise ValueError("Upstream artifact or report identity mismatch")
                upstream_report = json.loads(args.upstream_report.read_text())
                if sha256(args.upstream_terminal_report) != upstream_report.get("terminal_report_sha256"):
                    raise ValueError("Upstream terminal report identity mismatch")
                upstream_terminal = json.loads(args.upstream_terminal_report.read_text())
                if (
                    not upstream_report.get("passed")
                    or not upstream_terminal.get("completed")
                    or upstream_terminal.get("terminal_pack_sha256") != upstream_report.get("terminal_sha256")
                    or upstream_terminal.get("terminal_pack_fingerprint") != report["terminal_pack_fingerprint"]
                    or upstream_report.get("source_manifest_sha256") != manifest_hash
                    or upstream_report["rows"][0]["artifact_sha256"] != args.upstream_sha256
                ):
                    raise ValueError("Upstream report does not bind this source and terminal activation")
                captured_upstream = torch.load(args.upstream_file, map_location="cuda", weights_only=False)
                upstream = captured_upstream["native"]["inputs"]
                if any(not exact(upstream[key], captured_upstream["tp"]["inputs"][key]) for key in keys):
                    raise ValueError("Captured native and TP loss gradients differ")
                report["terminal_loss"] = float(captured_upstream["native"]["loss"].item())
                report["upstream_artifact_sha256"] = args.upstream_sha256
                report["upstream_report_sha256"] = args.upstream_report_sha256
                report["scope"] = (
                    "streamed decoder chain with cropped real prepared input and RF loss gradient; no input adapter backward, production schedule, or optimizer"
                )
            else:
                loss_inputs = {key: pack[key].detach().clone().requires_grad_() for key in keys}
                loss = (loss_inputs["full_only_seq"].square().mean() + loss_inputs["action_seq"].square().mean()) / 2
                values = torch.autograd.grad(loss, tuple(loss_inputs.values()), allow_unused=True)
                upstream = dict(zip(keys, values, strict=True))
                report["terminal_loss"] = float(loss.item())
            for index in reversed(range(args.layers)):
                load_layer(index)
                input_pack, state = boundary[index]
                results = []
                for model in (native, tp):
                    model.zero_grad(set_to_none=True)
                    local = copy.deepcopy(input_pack)
                    for key in keys:
                        local[key] = local[key].detach().clone().requires_grad_()
                    restore_rng(state)
                    out = model(local, None, None)[0]
                    outputs, grads = zip(
                        *[(out[key], upstream[key]) for key in keys if upstream[key] is not None], strict=True
                    )
                    torch.autograd.backward(outputs, grads)
                    results.append(
                        (
                            out,
                            {key: local[key].grad for key in keys},
                            {
                                name.removeprefix("layers.0."): None
                                if param.grad is None
                                else param.grad.detach().clone()
                                for name, param in model.named_parameters()
                            },
                            save_rng(),
                        )
                    )
                a, b = results
                if args.verify_monolithic:
                    native_gradient_hashes[index] = {name: tensor_hash(value) for name, value in a[2].items()}
                checks = {name: exact(a[2][name], b[2][name]) for name in a[2]}
                input_checks = {key: exact(a[1][key], b[1][key]) for key in keys}
                replay_checks = {
                    key: exact(a[0][key], (boundary[index + 1][0] if index + 1 < len(boundary) else pack)[key])
                    for key in keys
                }
                row = {
                    "layer": index,
                    "input_grad_exact": input_checks,
                    "parameter_grad_exact": checks,
                    "replay_forward_exact": replay_checks,
                    "rng_after_exact": rng_equal(a[3], b[3]),
                }
                report["backward"].append(row)
                publish()
                good = (
                    all(checks.values())
                    and all(input_checks.values())
                    and all(replay_checks.values())
                    and row["rng_after_exact"]
                )
                print(json.dumps({"backward": index, "exact": good}), flush=True)
                if not good:
                    torch.save(
                        {"input": input_pack, "upstream": upstream, "native": a[:3], "tp": b[:3], "rng_before": state},
                        args.output / f"backward_mismatch_layer{index}.pt",
                    )
                    report["first_failed_boundary"] = f"backward layer {index}"
                    publish()
                    break
                upstream = a[1]
                if index == 0:
                    input_gradient_path = args.output / "decoder_input_gradient.pt"
                    torch.save(
                        {key: None if value is None else value.detach().cpu() for key, value in upstream.items()},
                        input_gradient_path,
                    )
                    report["decoder_input_gradient_sha256"] = sha256(input_gradient_path)
                    publish()
    if args.verify_monolithic and len(report["backward"]) == args.layers and "first_failed_boundary" not in report:
        models = []
        for index in range(args.layers):
            load_layer(index)
            models.append(copy.deepcopy(native))
        initial = copy.deepcopy(boundary[0][0])
        for key in keys:
            initial[key] = initial[key].detach().clone().requires_grad_()
        source_inputs = {key: initial[key] for key in keys}
        restore_rng(boundary[0][1])
        with sdpa_kernel(SDPBackend.MATH):
            mono_pack = initial
            for model in models:
                mono_pack = model(mono_pack, None, None)[0]
            mono_loss = (mono_pack["full_only_seq"].square().mean() + mono_pack["action_seq"].square().mean()) / 2
            mono_loss.backward()
        mono = {
            "outputs_exact": {key: exact(mono_pack[key], pack[key]) for key in keys},
            "loss_exact": exact(mono_loss, loss),
            "input_grad_exact": {key: exact(source_inputs[key].grad, upstream[key]) for key in keys},
            "parameter_grad_hash_equal": {
                str(index): {
                    name: tensor_hash(parameter.grad) == native_gradient_hashes[index][name]
                    for name, parameter in model.named_parameters()
                }
                for index, model in enumerate(models)
            },
        }
        mono["passed"] = (
            all(mono["outputs_exact"].values())
            and mono["loss_exact"]
            and all(mono["input_grad_exact"].values())
            and all(all(values.values()) for values in mono["parameter_grad_hash_equal"].values())
        )
        report["native_monolithic_control"] = mono
        if not mono["passed"]:
            report["first_failed_boundary"] = "native monolithic control"
    if args.upstream_file and (
        sha256(args.upstream_file) != args.upstream_sha256
        or sha256(args.upstream_report) != args.upstream_report_sha256
        or sha256(args.upstream_terminal_report)
        != json.loads(args.upstream_report.read_text()).get("terminal_report_sha256")
    ):
        raise ValueError("Upstream artifact or report changed during replay")
    report["source_shard_sha256"] = source_hashes
    report["source_postcheck_passed"] = (
        (not args.boundary_file or sha256(args.boundary_file) == args.boundary_sha256)
        and sha256(manifest_path) == manifest_hash
        and all(sha256(Path(path)) == digest for path, digest in source_hashes.items())
    )
    report["completed"] = (
        len(report["forward"]) == args.layers
        and len(report["backward"]) == args.layers
        and "first_failed_boundary" not in report
        and report["source_postcheck_passed"]
    )
    publish()
    dist.destroy_process_group()
    if not report["completed"]:
        raise SystemExit("Chain did not match; inspect report")


if __name__ == "__main__":
    main()
