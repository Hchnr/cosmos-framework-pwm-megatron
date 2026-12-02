# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compare captured video down input gradients with a full-reduction FP64 oracle."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from tp_pp_single_gpu_layer_exact import exact, sha256
from tp_pp_tp2_kproj_width_replay import measure


def errors(reference, value):
    delta = value.double() - reference
    reference_norm = reference.norm().clamp_min(1e-300)
    return {
        "relative_l2": (delta.norm() / reference_norm).item(),
        "max_absolute_error": delta.abs().max().item(),
        "mean_absolute_error": delta.abs().mean().item(),
        "different_from_fp64_rounded_to_fp32": (
            value.contiguous().view(torch.int32) != reference.float().contiguous().view(torch.int32)
        )
        .sum()
        .item(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--trace-report-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise ValueError("deterministic cuBLAS workspace required")
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report_path = args.trace / "report.json"
    if sha256(report_path) != args.trace_report_sha256:
        raise ValueError("trace report identity mismatch")
    report = json.loads(report_path.read_text())
    if not report["native_trace_aa"] or not report["tp_trace_aa"] or report["first_forward_difference"] is not None:
        raise ValueError("trace invariance or forward identity missing")
    manifest = args.bundle / "manifest.json"
    entry = json.loads(manifest.read_text())["parameters"][
        "net.language_model.model.layers.0.mlp_moe_gen.down_proj.weight"
    ]
    tag = "layer00.mlp_moe_gen_down_proj"
    paths = [report_path, manifest] + [args.bundle / s["path"] for s in entry["shards"]]
    paths += [
        args.trace / arm / f"{tag}.{kind}.rank{rank}.pt"
        for arm, rank in [("native", 0), ("tp", 0), ("tp", 1)]
        for kind in ("input", "output_dgrad", "input_dgrad")
    ]
    hashes = {str(path): sha256(path) for path in paths}

    def value(arm, rank, kind):
        return torch.load(args.trace / arm / f"{tag}.{kind}.rank{rank}.pt", map_location="cpu", weights_only=False)[
            "value"
        ].cuda()

    dy = value("native", 0, "output_dgrad")
    x = value("native", 0, "input")
    dx = value("native", 0, "input_dgrad")
    shards = [
        torch.load(args.bundle / s["path"], map_location="cpu", weights_only=False, mmap=True)["state"][
            "master_param"
        ].cuda()
        for s in entry["shards"]
    ]
    ranks = []
    for rank, shard in enumerate(shards):
        local_x = value("tp", rank, "input")
        local_dy = value("tp", rank, "output_dgrad")
        native = dx.chunk(2, dim=1)[rank].contiguous()
        tp = value("tp", rank, "input_dgrad")
        direct = dy @ shard
        oracle = dy.double() @ shard.double()
        midpoint = dy.shape[1] // 2
        split_oracle = (
            dy[:, :midpoint].double() @ shard[:midpoint].double()
            + dy[:, midpoint:].double() @ shard[midpoint:].double()
        )
        ranks.append(
            {
                "rank": rank,
                "input_exact": exact(local_x, x.chunk(2, dim=1)[rank]),
                "upstream_exact": exact(local_dy, dy),
                "direct_vs_native": measure(native, direct),
                "tp_vs_native": measure(native, tp),
                "fp64_full_vs_split": {
                    "max_absolute_error": (oracle - split_oracle).abs().max().item(),
                    "relative_l2": ((oracle - split_oracle).norm() / oracle.norm().clamp_min(1e-300)).item(),
                },
                "native_vs_fp64": errors(oracle, native),
                "tp_vs_fp64": errors(oracle, tp),
                "direct_vs_fp64": errors(oracle, direct),
            }
        )
    result = {
        "scope": "Fixed real TP2 video down input-gradient; FP64 oracle uses full 4096-term reduction per output",
        "training_acceptance": False,
        "source_sha256": hashes,
        "ranks": ranks,
        "source_postcheck_passed": all(sha256(Path(path)) == digest for path, digest in hashes.items()),
    }
    result["completed"] = result["source_postcheck_passed"] and all(
        r["input_exact"] and r["upstream_exact"] and r["direct_vs_native"]["bitwise_equal"] for r in ranks
    )
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("oracle prerequisites failed")


if __name__ == "__main__":
    main()
