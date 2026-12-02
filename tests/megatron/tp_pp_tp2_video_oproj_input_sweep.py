# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replay an video row-parallel output projection and isolate its sum.

Full-width and both rank inputs/outputs must self-reproduce before alternative
output-row partitioning is evaluated. This is not an implementation or gate.
"""

import argparse
import json
import os
import time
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
    p.add_argument("--monitor-ack", type=Path)
    args = p.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        p.error("deterministic cuBLAS workspace required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    if args.monitor_ack:
        torch.cuda.init()
        deadline = time.monotonic() + 30
        while not args.monitor_ack.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("GPU monitor did not acknowledge the context")
            time.sleep(0.1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report_path = args.trace / "report.json"
    if sha256(report_path) != args.trace_report_sha256:
        raise ValueError("trace report identity mismatch")
    captured = json.loads(report_path.read_text())
    if not captured["native_trace_aa"] or not captured["tp_trace_aa"]:
        raise ValueError("trace A/A not proven")
    manifest_path = args.bundle / "manifest.json"
    entry = json.loads(manifest_path.read_text())["parameters"][
        "net.language_model.model.layers.0.self_attn.o_proj_moe_gen.weight"
    ]
    name = "self_attn_o_proj_moe_gen"
    paths = [report_path, manifest_path]
    for arm, rank in [("native", 0), ("tp", 0), ("tp", 1)]:
        paths.extend(args.trace / arm / f"layer00.{name}.{kind}.rank{rank}.pt" for kind in ("input", "output"))
    paths.extend(args.bundle / part["path"] for part in entry["shards"])
    hashes = {str(path): sha256(path) for path in paths}

    def value(arm, rank, kind):
        return torch.load(
            args.trace / arm / f"layer00.{name}.{kind}.rank{rank}.pt", map_location="cpu", weights_only=False
        )["value"].cuda()

    x = value("native", 0, "input")
    expected = value("native", 0, "output")
    xs = [value("tp", rank, "input") for rank in range(2)]
    tp_out = [value("tp", rank, "output") for rank in range(2)]
    weights = [
        torch.load(args.bundle / part["path"], map_location="cpu", weights_only=False, mmap=True)["state"][
            "master_param"
        ]
        .float()
        .cuda()
        for part in entry["shards"]
    ]
    weight = torch.cat(weights, dim=1)
    full = F.linear(x, weight)
    partial = [F.linear(xs[rank], weights[rank]) for rank in range(2)]
    reduced = partial[0] + partial[1]
    prereq = {
        "inputs": [exact(xs[i], x[:, i * xs[i].shape[1] : (i + 1) * xs[i].shape[1]]) for i in range(2)],
        "native": exact(full, expected),
        "tp_outputs": [exact(reduced, tp_out[i]) for i in range(2)],
        "tp_replicas": exact(tp_out[0], tp_out[1]),
    }
    result = {
        "scope": "one GPU replay of two-rank video row-parallel output projection",
        "training_acceptance": False,
        "prerequisites": prereq,
        "source_sha256": hashes,
        "alternatives": [],
    }
    if all(prereq["inputs"]) and prereq["native"] and all(prereq["tp_outputs"]) and prereq["tp_replicas"]:
        result["standard_vs_native"] = measure(full, reduced)
        ideal = F.linear(x.double(), weight.double())
        result["reference_fp32_vs_fp64"] = {
            "relative_l2": float((full.double() - ideal).norm() / ideal.norm().clamp_min(1e-30)),
            "max_absolute_error": float((full.double() - ideal).abs().max()),
        }
        result["sharded_fp32_vs_fp64"] = {
            "relative_l2": float((reduced.double() - ideal).norm() / ideal.norm().clamp_min(1e-30)),
            "max_absolute_error": float((reduced.double() - ideal).abs().max()),
        }
        out_width = weight.shape[0] // 2
        row_weights = [
            torch.cat([w[rank * out_width : (rank + 1) * out_width] for w in weights], dim=1) for rank in range(2)
        ]
        padded_results = []
        for rank, row_weight in enumerate(row_weights):
            padded_weight = torch.zeros_like(weight)
            padded_weight[rank * out_width : (rank + 1) * out_width].copy_(row_weight)
            output = F.linear(x, padded_weight)[:, rank * out_width : (rank + 1) * out_width]
            padded_results.append(measure(full[:, rank * out_width : (rank + 1) * out_width], output))
        result["padded_output_rows_vs_native"] = padded_results
        for seed in (None, 11, 42, 314, 2026):
            generator = None if seed is None else torch.Generator(device="cuda").manual_seed(seed)
            sample = x if seed is None else torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
            reference = F.linear(sample, weight)
            outputs = [F.linear(sample, w) for w in row_weights]
            alternative = torch.cat(outputs, dim=1)
            result["alternatives"].append(
                {"seed": seed, "output_row_partition_vs_native": measure(reference, alternative)}
            )
    else:
        result["first_failed_boundary"] = "Original native/TP inputs or outputs did not self-reproduce"
    result["source_postcheck_passed"] = all(sha256(Path(path)) == digest for path, digest in hashes.items())
    result["completed"] = len(result["alternatives"]) == 5 and result["source_postcheck_passed"]
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("Replay prerequisite failed")


if __name__ == "__main__":
    main()
