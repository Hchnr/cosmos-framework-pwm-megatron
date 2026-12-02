# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check original-column-shard video down weight gradients against captured native training."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
from tp_pp_single_gpu_layer_exact import exact, sha256


def measure(a, b):
    a, b = a.contiguous(), b.contiguous()
    different = (a.view(torch.int32) != b.view(torch.int32)).sum().item()
    delta = a.double() - b.double()
    return {
        "bitwise_equal": different == 0,
        "different_elements": different,
        "relative_l2": (delta.norm() / a.double().norm().clamp_min(1e-30)).item(),
        "max_absolute_error": delta.abs().max().item(),
    }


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
    trace_report = json.loads(report_path.read_text())
    if (
        not trace_report["native_trace_aa"]
        or not trace_report["tp_trace_aa"]
        or trace_report["first_forward_difference"] is not None
    ):
        raise ValueError("trace invariance or forward identity missing")
    tag = "layer00.mlp_moe_gen_down_proj"
    paths = [report_path, args.trace / "native_result.pt"] + [args.trace / f"tp_result.rank{i}.pt" for i in range(2)]
    paths += [
        args.trace / arm / f"{tag}.{kind}.rank{rank}.pt"
        for arm, rank in [("native", 0), ("tp", 0), ("tp", 1)]
        for kind in ("input", "output_dgrad")
    ]
    hashes = {str(path): sha256(path) for path in paths}

    def value(arm, rank, kind):
        return torch.load(args.trace / arm / f"{tag}.{kind}.rank{rank}.pt", map_location="cpu", weights_only=False)[
            "value"
        ].cuda()

    x, dy = value("native", 0, "input"), value("native", 0, "output_dgrad")
    native = torch.load(args.trace / "native_result.pt", map_location="cpu", weights_only=False, mmap=True)[
        "parameter_grads"
    ]["mlp_moe_gen.down_proj.weight"].cuda()
    w = torch.empty((dy.shape[1], x.shape[1]), device=x.device, dtype=x.dtype, requires_grad=True)
    replay = torch.autograd.grad(F.linear(x, w), w, dy)[0]
    result = {
        "scope": "TP2 video down weight gradient replay with captured first-layer input and upstream gradient",
        "training_acceptance": False,
        "source_sha256": hashes,
        "native_autograd_vs_captured": measure(native, replay),
        "ranks": [],
    }
    for rank in range(2):
        local_x, local_dy = value("tp", rank, "input"), value("tp", rank, "output_dgrad")
        tp = torch.load(args.trace / f"tp_result.rank{rank}.pt", map_location="cpu", weights_only=False, mmap=True)[
            "parameter_grads"
        ]["layers.0.mlp_moe_gen.down_proj.weight"].cuda()
        target = native.chunk(2, dim=1)[rank].contiguous()
        direct = dy.t() @ local_x
        result["ranks"].append(
            {
                "rank": rank,
                "input_exact": exact(local_x, x.chunk(2, dim=1)[rank]),
                "upstream_exact": exact(local_dy, dy),
                "direct_vs_native": measure(target, direct),
                "captured_tp_vs_native": measure(target, tp),
            }
        )
    result["source_postcheck_passed"] = all(sha256(Path(path)) == digest for path, digest in hashes.items())
    result["completed"] = (
        result["native_autograd_vs_captured"]["bitwise_equal"]
        and all(r["input_exact"] and r["upstream_exact"] for r in result["ranks"])
        and result["source_postcheck_passed"]
    )
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("weight gradient replay prerequisite failed")


if __name__ == "__main__":
    main()
