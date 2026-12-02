# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replay first TP2 action attention with fixed captured Q/K/V and mask.

A/A calibration is mandatory before comparing a full-head zero-padding
variant. The variant is diagnostic, not a production TP implementation.
"""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from tp_pp_single_gpu_layer_exact import exact, sha256
from tp_pp_tp2_kproj_width_replay import measure

from cosmos_framework.model.generator.mot.small_action_tower import attend


def main():
    p = argparse.ArgumentParser(description=__doc__)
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
    trace_report = args.trace / "report.json"
    if sha256(trace_report) != args.trace_report_sha256:
        raise ValueError("trace report identity mismatch")
    report = json.loads(trace_report.read_text())
    if not report["native_trace_aa"] or not report["tp_trace_aa"]:
        raise ValueError("trace A/A missing")
    paths = [trace_report]
    for arm, rank in [("native", 0), ("tp", 0), ("tp", 1)]:
        paths.extend(
            args.trace / arm / f"layer00.attention_call2.{kind}.rank{rank}.pt"
            for kind in ("query", "key", "value", "mask", "output")
        )
        paths.append(args.trace / arm / f"layer00.attention_call2.mask.rank{rank}.json")
    hashes = {str(path): sha256(path) for path in paths}

    def load(arm, rank, kind):
        return torch.load(
            args.trace / arm / f"layer00.attention_call2.{kind}.rank{rank}.pt", map_location="cpu", weights_only=False
        )["value"].cuda()

    native = {k: load("native", 0, k) for k in ("query", "key", "value", "mask", "output")}
    local = [{k: load("tp", rank, k) for k in ("query", "key", "value", "mask", "output")} for rank in range(2)]
    metadata = [
        json.loads((args.trace / arm / f"layer00.attention_call2.mask.rank{rank}.json").read_text())
        for arm, rank in [("native", 0), ("tp", 0), ("tp", 1)]
    ]
    if any(item["kwargs"] or item["mask_type"] != "torch.Tensor" or not item["full_mask_stored"] for item in metadata):
        raise ValueError("attention mask or options unsupported")
    with sdpa_kernel(SDPBackend.MATH):
        nout = attend(native["query"], native["key"], native["value"], native["mask"])
        lout = [attend(item["query"], item["key"], item["value"], item["mask"]) for item in local]
        prereq = {
            "native": exact(nout, native["output"]),
            "local": [exact(lout[i], local[i]["output"]) for i in range(2)],
            "inputs": [
                {
                    k: exact(local[i][k], native[k][:, i * local[i][k].shape[1] : (i + 1) * local[i][k].shape[1]])
                    for k in ("query", "key", "value")
                }
                for i in range(2)
            ],
            "masks": [exact(native["mask"], item["mask"]) for item in local],
        }
        result = {
            "scope": "fixed captured action attention; single GPU; FP32 SDPA math",
            "training_acceptance": False,
            "prerequisites": prereq,
            "source_sha256": hashes,
            "ranks": [],
        }
        if (
            prereq["native"]
            and all(prereq["local"])
            and all(prereq["masks"])
            and all(all(v.values()) for v in prereq["inputs"])
        ):

            def math_parts(item):
                q = item["query"].transpose(0, 1)[None]
                k = item["key"].transpose(0, 1)[None]
                v = item["value"].transpose(0, 1)[None]
                additive_mask = torch.zeros_like(item["mask"], dtype=q.dtype).masked_fill_(
                    ~item["mask"], float("-inf")
                )[None, None]
                out, weights = torch.ops.aten._scaled_dot_product_attention_math.default(
                    q, k, v, additive_mask, 0.0, False, None, scale=128**-0.5, enable_gqa=True
                )
                expanded_k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
                scale = math.sqrt(128**-0.5)
                scores = torch.matmul(q * scale, (expanded_k * scale).transpose(-2, -1)) + additive_mask
                manual_weights = torch.ops.aten._safe_softmax.default(scores, -1, None)
                return out[0].transpose(0, 1).flatten(1), weights, scores, manual_weights

            native_math = math_parts(native)

            def product_output(item, weights):
                values = item["value"].transpose(0, 1)[None]
                values = values.repeat_interleave(weights.shape[1] // values.shape[1], dim=1)
                return torch.matmul(weights, values)[0].transpose(0, 1).flatten(1)

            native_product = product_output(native, native_math[1])
            native_product_exact = exact(native_product, nout)
            native_math_exact = exact(native_math[0], nout)
            native_softmax_exact = exact(native_math[1], native_math[3])
            result["math_decomposition_prerequisites"] = {
                "native_output_exact": native_math_exact,
                "native_softmax_exact": native_softmax_exact,
                "native_product_exact": native_product_exact,
            }
            for rank, item in enumerate(local):
                local_math = math_parts(item)
                local_math_exact = exact(local_math[0], lout[rank])
                local_softmax_exact = exact(local_math[1], local_math[3])
                local_product = product_output(item, local_math[1])
                local_product_exact = exact(local_product, lout[rank])
                math_checks = {
                    "local_output_exact": local_math_exact,
                    "local_softmax_exact": local_softmax_exact,
                    "local_product_exact": local_product_exact,
                }
                if native_math_exact and local_math_exact:
                    width = local_math[1].shape[1]
                    math_checks["weights_vs_native"] = measure(
                        native_math[1][:, rank * width : (rank + 1) * width], local_math[1]
                    )
                    if native_softmax_exact and local_softmax_exact:
                        native_scores = native_math[2][:, rank * width : (rank + 1) * width]
                        local_scores = local_math[2]
                        valid = torch.isfinite(native_scores)
                        if not torch.equal(valid, torch.isfinite(local_scores)):
                            raise ValueError("Native and TP score masks differ")
                        math_checks["score_mask_exact"] = True
                        math_checks["valid_scores_vs_native"] = measure(native_scores[valid], local_scores[valid])
                operands = []
                for key in ("query", "key", "value"):
                    padded = torch.zeros_like(native[key])
                    width = item[key].shape[1]
                    padded[:, rank * width : (rank + 1) * width, :].copy_(item[key])
                    operands.append(padded)
                candidate = attend(*operands, item["mask"])
                output_width = lout[rank].shape[-1]
                sliced = candidate[:, rank * output_width : (rank + 1) * output_width]
                expected = nout[:, rank * output_width : (rank + 1) * output_width]
                query_row_trials = []
                for extra in (*range(1, 21), 26, 58, 122, 250):
                    q = torch.cat((item["query"], item["query"].new_zeros((extra, *item["query"].shape[1:]))), dim=0)
                    mask = torch.cat((item["mask"], item["mask"][:1].expand(extra, -1)), dim=0)
                    padded_rows = attend(q, item["key"], item["value"], mask)[: item["query"].shape[0]]
                    query_row_trials.append(
                        {
                            "query_rows": q.shape[0],
                            "vs_native": measure(expected, padded_rows),
                            "vs_local": measure(lout[rank], padded_rows),
                        }
                    )
                result["ranks"].append(
                    {
                        "rank": rank,
                        "query_row_trials": query_row_trials,
                        "math_decomposition": math_checks,
                        "local_vs_native": measure(expected, lout[rank]),
                        "full_head_padding_vs_native": measure(expected, sliced),
                    }
                )
        else:
            result["first_failed_boundary"] = "attention original operands or outputs did not self-reproduce"
    result["source_postcheck_passed"] = all(sha256(Path(path)) == digest for path, digest in hashes.items())
    result["completed"] = len(result["ranks"]) == 2 and result["source_postcheck_passed"]
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["completed"]:
        raise SystemExit("Attention replay prerequisite failed")


if __name__ == "__main__":
    main()
