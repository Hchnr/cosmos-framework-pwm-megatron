# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Test a fixed cuBLASLt algorithm for genuine TP2 action K/V GEMMs across fixed inputs.

The captured input is checked against both trace arms first. Synthetic seeds
exercise additional values at the same real shape; only local forward is tested.
"""

import argparse
import hashlib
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
    p.add_argument("--helper-dir", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        p.error("deterministic cuBLAS workspace required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest_path = args.bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())["parameters"]
    report_path = args.trace / "report.json"
    if sha256(report_path) != args.trace_report_sha256:
        raise ValueError("Trace report identity mismatch")
    report = json.loads(report_path.read_text())
    if not report["native_trace_aa"] or not report["tp_trace_aa"]:
        raise ValueError("Trace A/A missing")
    paths = [manifest_path, report_path]
    for kind in ("k", "v"):
        entry = manifest[f"net.language_model.model.layers.0.action_block_moe_gen_action.{kind}_proj.weight"]
        paths += [args.bundle / s["path"] for s in entry["shards"]]
        paths += [
            args.trace / f"native/layer00.action_block_moe_gen_action_{kind}_proj.{key}.rank0.pt"
            for key in ("input", "output")
        ]
        paths += [
            args.trace / f"tp/layer00.action_block_moe_gen_action_{kind}_proj.{key}.rank{rank}.pt"
            for rank in range(2)
            for key in ("input", "output")
        ]
    paths.extend(args.helper_dir / name for name in ("lt_api.py", "geometry.py", "lt_probe.cc", "lt_probe.so"))
    sources = {str(path): sha256(path) for path in paths}
    import sys

    sys.path.insert(0, str(args.helper_dir))
    import lt_api

    def read(path):
        return torch.load(path, map_location="cpu", weights_only=False)["value"].cuda()

    rows = []
    for kind in ("k", "v"):
        entry = manifest[f"net.language_model.model.layers.0.action_block_moe_gen_action.{kind}_proj.weight"]
        weights = [
            torch.load(args.bundle / part["path"], map_location="cpu", weights_only=False, mmap=True)["state"][
                "master_param"
            ]
            .float()
            .cuda()
            for part in entry["shards"]
        ]
        ref_weight = torch.cat(weights, dim=0)
        captured = read(args.trace / f"native/layer00.action_block_moe_gen_action_{kind}_proj.input.rank0.pt")
        target = read(args.trace / f"native/layer00.action_block_moe_gen_action_{kind}_proj.output.rank0.pt")
        local_input = [
            read(args.trace / f"tp/layer00.action_block_moe_gen_action_{kind}_proj.input.rank{rank}.pt")
            for rank in range(2)
        ]
        local_target = [
            read(args.trace / f"tp/layer00.action_block_moe_gen_action_{kind}_proj.output.rank{rank}.pt")
            for rank in range(2)
        ]
        if not exact(F.linear(captured, ref_weight), target) or any(
            not exact(captured, local_input[i]) or not exact(F.linear(local_input[i], weights[i]), local_target[i])
            for i in range(2)
        ):
            raise ValueError(f"{kind} captured originals did not reproduce")
        for seed in (None, 11, 42, 314, 2026):
            if seed is None:
                x = captured
            else:
                generator = torch.Generator(device="cuda").manual_seed(seed)
                x = torch.randn(captured.shape, device="cuda", dtype=torch.float32, generator=generator)
            full = F.linear(x, ref_weight)
            for rank in range(2):
                expected = full[:, rank * weights[rank].shape[0] : (rank + 1) * weights[rank].shape[0]]
                local = F.linear(x, weights[rank])
                probe = lt_api.Probe(x, weights[rank], 16, 16384)
                try:
                    meta = probe.metadata(0)
                    if (
                        meta["opaque_config_sha256"]
                        != "e90c7d48b940b65551602c4fb079c87ee489cf885d56619b340cb1d5be1a74a6"
                    ):
                        raise ValueError("cuBLASLt algorithm configuration changed")
                    candidate = torch.empty((6, 512), dtype=x.dtype, device=x.device)
                    probe.run(0, candidate)
                    probe.synchronize()
                    path = args.output / f"{kind}.seed{seed}.rank{rank}.pt"
                    torch.save(candidate.cpu(), path)
                finally:
                    probe.close()
                rows.append(
                    {
                        "kind": kind,
                        "seed": seed,
                        "rank": rank,
                        "input_sha256": hashlib.sha256(
                            x.cpu().contiguous().view(torch.uint8).numpy().tobytes()
                        ).hexdigest(),
                        "baseline": measure(expected, local),
                        "lt_candidate": measure(expected, candidate),
                        "candidate_file_sha256": sha256(path),
                    }
                )
    result = {
        "scope": "TP2 action K/V cuBLASLt forward; one captured and four synthetic inputs; shape 6x1280",
        "training_acceptance": False,
        "rows": rows,
        "source_sha256": sources,
        "source_postcheck_passed": all(sha256(Path(path)) == digest for path, digest in sources.items()),
    }
    result["all_lt_exact"] = len(rows) == 20 and all(row["lt_candidate"]["bitwise_equal"] for row in rows)
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["source_postcheck_passed"]:
        raise SystemExit("Source identity changed")


if __name__ == "__main__":
    main()
