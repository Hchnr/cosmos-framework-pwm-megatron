# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replay TP2 video down input gradient after forward boundaries align.

First reproduce native and redistributed-output TP input gradients from the
captured upstream gradient. Then test local dY @ original input-column weight;
this is a diagnostic, not a production backward or full-training gate.
"""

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
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        p.error("deterministic cuBLAS workspace required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report_path = args.trace / "report.json"
    if sha256(report_path) != args.trace_report_sha256:
        raise ValueError("trace report identity mismatch")
    captured = json.loads(report_path.read_text())
    if (
        not captured["native_trace_aa"]
        or not captured["tp_trace_aa"]
        or captured["first_forward_difference"] is not None
    ):
        raise ValueError("trace invariance or forward identity missing")
    manifest_path = args.bundle / "manifest.json"
    entry = json.loads(manifest_path.read_text())["parameters"][
        "net.language_model.model.layers.0.mlp_moe_gen.down_proj.weight"
    ]
    tag = "mlp_moe_gen_down_proj"
    kinds = ("input", "output", "input_dgrad", "output_dgrad")
    paths = [report_path, manifest_path]
    for arm, rank in [("native", 0), ("tp", 0), ("tp", 1)]:
        paths.extend(args.trace / arm / f"layer00.{tag}.{kind}.rank{rank}.pt" for kind in kinds)
    paths.extend(args.bundle / part["path"] for part in entry["shards"])
    hashes = {str(path): sha256(path) for path in paths}

    def value(arm, rank, kind):
        return torch.load(
            args.trace / arm / f"layer00.{tag}.{kind}.rank{rank}.pt", map_location="cpu", weights_only=False
        )["value"].cuda()

    x = value("native", 0, "input")
    y = value("native", 0, "output")
    dx = value("native", 0, "input_dgrad")
    dy = value("native", 0, "output_dgrad")
    xs = [value("tp", i, "input") for i in range(2)]
    ys = [value("tp", i, "output") for i in range(2)]
    dxs = [value("tp", i, "input_dgrad") for i in range(2)]
    dys = [value("tp", i, "output_dgrad") for i in range(2)]
    shards = [
        torch.load(args.bundle / part["path"], map_location="cpu", weights_only=False, mmap=True)["state"][
            "master_param"
        ].cuda()
        for part in entry["shards"]
    ]
    weight = torch.cat(shards, dim=1)
    native_x = x.detach().clone().requires_grad_()
    native_y = F.linear(native_x, weight)
    native_dx = torch.autograd.grad(native_y, native_x, dy)[0]
    row_width = weight.shape[0] // 2
    row_weights = [torch.cat([w[i * row_width : (i + 1) * row_width] for w in shards], dim=1) for i in range(2)]
    partial = []
    local_outputs = []
    for rank in range(2):
        xfull = x.detach().clone().requires_grad_()
        out = F.linear(xfull, row_weights[rank])
        local_outputs.append(out.detach())
        partial.append(
            torch.autograd.grad(out, xfull, dy[:, rank * row_width : (rank + 1) * row_width].contiguous())[0]
        )
    combined = partial[0] + partial[1]
    split = combined.chunk(2, dim=1)
    prereq = {
        "native_output": exact(native_y, y),
        "native_input_grad": exact(native_dx, dx),
        "inputs": [exact(xs[i], x[:, i * xs[i].shape[1] : (i + 1) * xs[i].shape[1]]) for i in range(2)],
        "outputs": [exact(ys[i], y) for i in range(2)],
        "upstream": [exact(dys[i], dy) for i in range(2)],
        "row_outputs": exact(torch.cat(local_outputs, dim=1), y),
        "tp_input_grad": [exact(split[i], dxs[i]) for i in range(2)],
    }
    result = {
        "scope": "TP2 video down VJP replay on fixed captured first-layer input and upstream gradient",
        "training_acceptance": False,
        "prerequisites": prereq,
        "source_sha256": hashes,
        "ranks": [],
    }
    if all(v if isinstance(v, bool) else all(v) for v in prereq.values()):
        for rank in range(2):
            direct = torch.matmul(dy, shards[rank])
            expected = dx[:, rank * shards[rank].shape[1] : (rank + 1) * shards[rank].shape[1]]
            rows = []
            for extra in (1, 4, 8, 16, 32, 64, 128, 181, 256):
                padded = torch.cat((dy, dy.new_zeros((extra, dy.shape[1]))), dim=0)
                trial = torch.matmul(padded, shards[rank])[: dy.shape[0]]
                rows.append({"total_rows": int(padded.shape[0]), "vs_native": measure(expected, trial)})
            path = args.output / f"rank{rank}.pt"
            torch.save({"native_dx": expected.cpu(), "tp_dx": dxs[rank].cpu(), "direct_dx": direct.cpu()}, path)
            result["ranks"].append(
                {
                    "rank": rank,
                    "tp_vs_native": measure(expected, dxs[rank]),
                    "direct_column_shard_vs_native": measure(expected, direct),
                    "row_trials": rows,
                    "tensor_sha256": sha256(path),
                }
            )
    else:
        result["first_failed_boundary"] = "native or TP VJP did not self-reproduce"
    result["source_postcheck_passed"] = all(sha256(Path(path)) == digest for path, digest in hashes.items())
    result["completed"] = len(result["ranks"]) == 2 and result["source_postcheck_passed"]
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("VJP replay prerequisite failed")


if __name__ == "__main__":
    main()
