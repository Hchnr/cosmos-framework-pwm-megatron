# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Bounded single-GPU cuBLASLt probe of a captured TP2 action down output-row partition.

Only after original native and local outputs reproduce bitwise, compare up to
16 heuristics at each of two fixed workspace caps. A local hit is diagnostic,
not a production implementation or full-model acceptance.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from tp_pp_single_gpu_layer_exact import exact, sha256
from tp_pp_tp2_kproj_width_replay import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--trace-report-sha256", required=True)
    parser.add_argument("--helper-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("expected deterministic cuBLAS workspace")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    trace_report = args.trace / "report.json"
    if sha256(trace_report) != args.trace_report_sha256:
        raise ValueError("Trace report identity mismatch")
    trace = json.loads(trace_report.read_text())
    if not trace["native_trace_aa"] or not trace["tp_trace_aa"]:
        raise ValueError("Trace A/A missing")
    manifest_path = args.bundle / "manifest.json"
    entry = json.loads(manifest_path.read_text())["parameters"][
        "net.language_model.model.layers.0.action_block_moe_gen_action.down_proj.weight"
    ]
    library = Path(
        "/share-mixed/project/eai_pwm/home/hcr/venv/cosmos-framework-pwm-cu130-train/lib/python3.13/site-packages/nvidia/cu13/lib/libcublasLt.so.13"
    ).resolve()
    sources = [
        manifest_path,
        trace_report,
        library,
        *[args.helper_dir / name for name in ("lt_api.py", "geometry.py", "lt_probe.cc", "lt_probe.so")],
        args.trace / "native/layer00.action_block_moe_gen_action_down_proj.input.rank0.pt",
        args.trace / "native/layer00.action_block_moe_gen_action_down_proj.output.rank0.pt",
    ]
    for rank in range(2):
        sources.extend(
            (
                args.trace / f"tp/layer00.action_block_moe_gen_action_down_proj.input.rank{rank}.pt",
                args.trace / f"tp/layer00.action_block_moe_gen_action_down_proj.output.rank{rank}.pt",
                args.bundle / entry["shards"][rank]["path"],
            )
        )
    hashes = {str(path): sha256(path) for path in sources}
    sys.path.insert(0, str(args.helper_dir))
    import lt_api

    def value(path):
        return torch.load(path, map_location="cpu", weights_only=False)["value"].cuda()

    x = value(args.trace / "native/layer00.action_block_moe_gen_action_down_proj.input.rank0.pt")
    native = value(args.trace / "native/layer00.action_block_moe_gen_action_down_proj.output.rank0.pt")
    xs = [
        value(args.trace / f"tp/layer00.action_block_moe_gen_action_down_proj.input.rank{rank}.pt") for rank in range(2)
    ]
    saved = [
        value(args.trace / f"tp/layer00.action_block_moe_gen_action_down_proj.output.rank{rank}.pt")
        for rank in range(2)
    ]
    weights = [
        torch.load(args.bundle / entry["shards"][rank]["path"], map_location="cpu", weights_only=False, mmap=True)[
            "state"
        ]["master_param"]
        .float()
        .cuda()
        for rank in range(2)
    ]
    full_weight = torch.cat(weights, dim=1)
    full = F.linear(x, full_weight)
    local = [F.linear(xs[i], weights[i]) for i in range(2)]
    reduced = local[0] + local[1]
    prereq = {
        "native": exact(full, native),
        "local": [exact(reduced, saved[i]) for i in range(2)],
        "inputs": [exact(x[:, i * xs[i].shape[1] : (i + 1) * xs[i].shape[1]], xs[i]) for i in range(2)],
    }
    output_weights = [torch.cat([w[i * 640 : (i + 1) * 640] for w in weights], dim=1) for i in range(2)]
    result = {
        "scope": "bounded TP2 action down output-row partition cuBLASLt heuristic replay; one captured input",
        "training_acceptance": False,
        "prerequisites": prereq,
        "source_sha256": hashes,
        "cases": [],
    }
    if not prereq["native"] or not all(prereq["local"]) or not all(prereq["inputs"]):
        raise ValueError("Original outputs did not reproduce; no algorithm search allowed")
    start = time.monotonic()
    for seed in (None, 11, 42, 314, 2026):
        if seed is None:
            sample = x
        else:
            generator = torch.Generator(device="cuda").manual_seed(seed)
            sample = torch.randn(x.shape, device="cuda", dtype=x.dtype, generator=generator)
        target = F.linear(sample, full_weight)
        target_path = args.output / f"seed{seed}.target.pt"
        torch.save(target.cpu(), target_path)
        for rank in range(2):
            probe = lt_api.Probe(sample, output_weights[rank], 16, 16384)
            try:
                meta = probe.metadata(0)
                if meta["opaque_config_sha256"] != "e90c7d48b940b65551602c4fb079c87ee489cf885d56619b340cb1d5be1a74a6":
                    raise ValueError("cuBLASLt algorithm identity changed")
                out = torch.empty((6, 640), device="cuda", dtype=torch.float32)
                probe.run(0, out)
                probe.synchronize()
                metrics = measure(target[:, rank * 640 : (rank + 1) * 640], out)
                path = args.output / f"seed{seed}.rank{rank}.pt"
                torch.save(out.cpu(), path)
                result["cases"].append(
                    {
                        "seed": seed,
                        "rank": rank,
                        "algorithm": meta,
                        "metrics": metrics,
                        "output_sha256": sha256(path),
                        "target_sha256": sha256(target_path),
                    }
                )
                if time.monotonic() - start > 120:
                    raise TimeoutError("Probe deadline")
            finally:
                probe.close()
    mapped = {
        str(Path(line.split()[-1]).resolve())
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libcublasLt.so" in line and line.split()[-1].startswith("/")
    }
    result["mapped_cublaslt"] = sorted(mapped)
    result["source_postcheck_passed"] = mapped == {str(library)} and all(
        sha256(Path(path)) == digest for path, digest in hashes.items()
    )
    result["completed"] = len(result["cases"]) == 10 and result["source_postcheck_passed"]
    result["exact_count"] = sum(case["metrics"]["bitwise_equal"] for case in result["cases"])
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("Probe or identity check failed")


if __name__ == "__main__":
    main()
