# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Isolate gate/up input-gradient contributions after aligned video down backward."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
from tp_pp_single_gpu_layer_exact import exact, sha256
from tp_pp_tp2_kproj_width_replay import measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--trace-report-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report_path = args.trace / "report.json"
    if sha256(report_path) != args.trace_report_sha256:
        raise ValueError("trace report identity mismatch")
    r = json.loads(report_path.read_text())
    if not r["native_trace_aa"] or not r["tp_trace_aa"] or r["first_forward_difference"] is not None:
        raise ValueError("trace invariance or forward identity missing")
    manifest_path = args.bundle / "manifest.json"
    entries = json.loads(manifest_path.read_text())["parameters"]
    shards = {
        name: entries[f"net.language_model.model.layers.0.mlp_moe_gen.{name}_proj.weight"]["shards"]
        for name in ("gate", "up")
    }
    paths = [report_path, manifest_path] + [args.bundle / s["path"] for parts in shards.values() for s in parts]
    paths += [
        args.trace / arm / f"layer00.mlp_moe_gen_{name}_proj.{kind}.rank{rank}.pt"
        for arm, rank in [("native", 0), ("tp", 0), ("tp", 1)]
        for name in ("gate", "up")
        for kind in ("input", "output_dgrad", "input_dgrad")
    ]
    hashes = {str(path): sha256(path) for path in paths}

    def value(arm, rank, name, kind):
        return torch.load(
            args.trace / arm / f"layer00.mlp_moe_gen_{name}_proj.{kind}.rank{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )["value"].cuda()

    def vjp(x, w, dy, padded):
        z = x.detach().requires_grad_()
        y = F.linear(F.pad(z, (0, 0, 0, padded)), w)[: z.shape[0]]
        return torch.autograd.grad(y, z, dy)[0]

    weights = {
        name: [
            torch.load(args.bundle / s["path"], map_location="cpu", weights_only=False, mmap=True)["state"][
                "master_param"
            ].cuda()
            for s in parts
        ]
        for name, parts in shards.items()
    }
    x = value("native", 0, "gate", "input")
    native_dy = {name: value("native", 0, name, "output_dgrad") for name in weights}
    native_dx = value("native", 0, "gate", "input_dgrad")
    native_parts = {name: vjp(x, torch.cat(weights[name], dim=0), native_dy[name], 0) for name in weights}
    native_sum = native_parts["gate"] + native_parts["up"]
    local_parts = {
        name: [vjp(x, weights[name][i], native_dy[name].chunk(2, dim=1)[i].contiguous(), 256) for i in range(2)]
        for name in weights
    }
    tp_sum = sum(local_parts["gate"]) + sum(local_parts["up"])
    result = {
        "scope": "Fixed captured TP2 video MLP gate/up gradient contributions; down backward aligned",
        "training_acceptance": False,
        "source_sha256": hashes,
        "native_replay_vs_capture": measure(native_dx, native_sum),
        "ranks": [],
    }
    for i in range(2):
        result["ranks"].append(
            {
                "rank": i,
                "inputs_exact": all(exact(value("tp", i, name, "input"), x) for name in weights),
                "upstream_exact": {
                    name: exact(value("tp", i, name, "output_dgrad"), native_dy[name].chunk(2, dim=1)[i])
                    for name in weights
                },
                "tp_replay_vs_capture": measure(value("tp", i, "gate", "input_dgrad"), tp_sum),
                "tp_vs_native": measure(native_dx, value("tp", i, "gate", "input_dgrad")),
            }
        )
    result["contributions"] = {name: measure(native_parts[name], sum(local_parts[name])) for name in weights}
    result["column_shard_trials"] = {}
    for name in weights:
        full_weight = torch.cat(weights[name], dim=0)
        columns = [native_dy[name] @ part.contiguous() for part in full_weight.chunk(2, dim=1)]
        reconstructed = torch.cat(columns, dim=1)
        oracle = native_dy[name].double() @ full_weight.double()

        def relative_error(value):
            return ((value.double() - oracle).norm() / oracle.norm().clamp_min(1e-300)).item()

        result["column_shard_trials"][name] = {
            "direct_vs_native": measure(native_parts[name], reconstructed),
            "native_vs_fp64_relative_l2": relative_error(native_parts[name]),
            "tp_vs_fp64_relative_l2": relative_error(sum(local_parts[name])),
            "direct_vs_fp64_relative_l2": relative_error(reconstructed),
        }
    result["source_postcheck_passed"] = all(sha256(Path(path)) == digest for path, digest in hashes.items())
    result["completed"] = (
        result["source_postcheck_passed"]
        and result["native_replay_vs_capture"]["bitwise_equal"]
        and all(
            a["inputs_exact"] and all(a["upstream_exact"].values()) and a["tp_replay_vs_capture"]["bitwise_equal"]
            for a in result["ranks"]
        )
    )
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("gradient replay prerequisite failed")


if __name__ == "__main__":
    main()
