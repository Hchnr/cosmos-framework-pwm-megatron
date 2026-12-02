# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replay captured first TP2 K projection and isolate projection width.

Only compare width variants after exactly reproducing both captured operands
and outputs. The padded variant is a diagnostic, not a TP implementation.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from tp_pp_single_gpu_layer_exact import exact, sha256


def measure(a, b):
    left = a.detach().cpu().contiguous()
    right = b.detach().cpu().contiguous()
    different = (
        left.reshape(-1).view(torch.uint8).reshape(left.numel(), left.element_size())
        != right.reshape(-1).view(torch.uint8).reshape(right.numel(), right.element_size())
    ).any(dim=1)
    delta = left.double() - right.double()
    return {
        "bitwise_equal": exact(left, right),
        "different_elements": int(different.sum()),
        "relative_l2": float(delta.norm() / left.double().norm().clamp_min(1e-30)),
        "max_absolute_error": float(delta.abs().max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--trace-report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        parser.error("deterministic cuBLAS workspace required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    report_path = args.trace / "report.json"
    if sha256(report_path) != args.trace_report_sha256:
        raise ValueError("Trace report identity mismatch")
    report = json.loads(report_path.read_text())
    if not report["native_trace_aa"] or not report["tp_trace_aa"]:
        raise ValueError("Trace A/A was not established")
    manifest_path = args.bundle / "manifest.json"
    entry = json.loads(manifest_path.read_text())["parameters"][
        "net.language_model.model.layers.0.self_attn.k_proj_moe_gen.weight"
    ]
    paths = [
        manifest_path,
        report_path,
        args.trace / "native/layer00.self_attn_k_proj_moe_gen.input.rank0.pt",
        args.trace / "native/layer00.self_attn_k_proj_moe_gen.output.rank0.pt",
    ]
    for rank in range(2):
        paths += [
            args.trace / f"tp/layer00.self_attn_k_proj_moe_gen.input.rank{rank}.pt",
            args.trace / f"tp/layer00.self_attn_k_proj_moe_gen.output.rank{rank}.pt",
            args.bundle / entry["shards"][rank]["path"],
        ]
    hashes = {str(path): sha256(path) for path in paths}

    def value(path):
        return torch.load(path, map_location="cpu", weights_only=False)["value"].cuda()

    x = value(paths[2])
    native_saved = value(paths[3])
    x_local = [value(args.trace / f"tp/layer00.self_attn_k_proj_moe_gen.input.rank{rank}.pt") for rank in range(2)]
    saved = [value(args.trace / f"tp/layer00.self_attn_k_proj_moe_gen.output.rank{rank}.pt") for rank in range(2)]
    weights = [
        torch.load(args.bundle / entry["shards"][rank]["path"], map_location="cpu", weights_only=False, mmap=True)[
            "state"
        ]["master_param"]
        .float()
        .cuda()
        for rank in range(2)
    ]
    full_weight = torch.cat(weights, dim=0)
    full = F.linear(x, full_weight)
    local = [F.linear(x_local[rank], weights[rank]) for rank in range(2)]
    checks = {
        "input_identical": [exact(x, t) for t in x_local],
        "native_self_reproduced": exact(full, native_saved),
        "local_self_reproduced": [exact(local[i], saved[i]) for i in range(2)],
    }
    result = {
        "scope": "one GPU replay of TP2 first-layer video K projection; fixed captured input and weights",
        "training_acceptance": False,
        "prerequisites": checks,
        "source_sha256": hashes,
        "ranks": [],
    }
    if all(checks["input_identical"]) and checks["native_self_reproduced"] and all(checks["local_self_reproduced"]):
        for rank in range(2):
            padded = torch.zeros_like(full_weight)
            padded[rank * weights[rank].shape[0] : (rank + 1) * weights[rank].shape[0]].copy_(weights[rank])
            padded_result = F.linear(x, padded)[:, rank * weights[rank].shape[0] : (rank + 1) * weights[rank].shape[0]]
            expected = full[:, rank * weights[rank].shape[0] : (rank + 1) * weights[rank].shape[0]]
            stride_trials = []
            for extra in (1, 8, 16, 32, 256, 4096):
                physical = torch.empty((x.shape[0], x.shape[1] + extra), dtype=x.dtype, device=x.device)
                strided = physical[:, : x.shape[1]]
                strided.copy_(x)
                if not exact(strided, x):
                    raise ValueError("Stride trial changed input values")
                result_strided = F.linear(strided, weights[rank])
                stride_trials.append(
                    {
                        "input_stride": list(strided.stride()),
                        "vs_native": measure(expected, result_strided),
                        "vs_local": measure(local[rank], result_strided),
                    }
                )
            weight_stride_trials = []
            output_stride_trials = []
            for extra in (1, 8, 16, 32, 256, 4096):
                weight_storage = torch.empty(
                    (weights[rank].shape[0], weights[rank].shape[1] + extra),
                    dtype=weights[rank].dtype,
                    device=weights[rank].device,
                )
                strided_weight = weight_storage[:, : weights[rank].shape[1]]
                strided_weight.copy_(weights[rank])
                if not exact(strided_weight, weights[rank]):
                    raise ValueError("Weight stride trial changed values")
                result_weight = F.linear(x, strided_weight)
                weight_stride_trials.append(
                    {
                        "weight_stride": list(strided_weight.stride()),
                        "vs_native": measure(expected, result_weight),
                        "vs_local": measure(local[rank], result_weight),
                    }
                )
                output_storage = torch.empty(
                    (x.shape[0], weights[rank].shape[0] + extra), dtype=x.dtype, device=x.device
                )
                output = output_storage[:, : weights[rank].shape[0]]
                torch.mm(x, weights[rank].t(), out=output)
                output_stride_trials.append(
                    {
                        "output_stride": list(output.stride()),
                        "vs_native": measure(expected, output),
                        "vs_local": measure(local[rank], output),
                    }
                )
            row_count_trials = []
            for extra_rows in (1, 8, 16, 32, 64, 128, 256, 384, 512, 640):
                expanded_x = torch.zeros((x.shape[0] + extra_rows, x.shape[1]), dtype=x.dtype, device=x.device)
                expanded_x[: x.shape[0]].copy_(x)
                if not exact(expanded_x[: x.shape[0]], x):
                    raise ValueError("Row count trial changed original inputs")
                output_rows = F.linear(expanded_x, weights[rank])[: x.shape[0]]
                row_count_trials.append(
                    {
                        "total_rows": expanded_x.shape[0],
                        "vs_native": measure(expected, output_rows),
                        "vs_local": measure(local[rank], output_rows),
                    }
                )
            result["ranks"].append(
                {
                    "rank": rank,
                    "row_count_trials": row_count_trials,
                    "stride_trials": stride_trials,
                    "weight_stride_trials": weight_stride_trials,
                    "output_stride_trials": output_stride_trials,
                    "local_vs_native": measure(expected, local[rank]),
                    "padded_vs_native": measure(expected, padded_result),
                    "padded_vs_local": measure(local[rank], padded_result),
                }
            )
    else:
        result["first_failed_boundary"] = "original replay did not reproduce both arms"
    result["source_postcheck_passed"] = all(sha256(Path(path)) == digest for path, digest in hashes.items())
    result["completed"] = len(result["ranks"]) == 2 and result["source_postcheck_passed"]
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("Prerequisite or identity check failed")


if __name__ == "__main__":
    main()
