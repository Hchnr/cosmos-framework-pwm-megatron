# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stream full native/TP4 layer captures into per-tensor numerical metrics.

Only compare coordinates when all four ranks are present and the native/TP
shape relationship is unambiguous. Replicated TP tensors must agree exactly;
unresolved captures are emitted as coverage records rather than zero errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch

from tools.tensor_numerical_metrics import compare_tensors

NAME = re.compile(r"^layer(?P<layer>\d+)\.(?P<tag>[^.]+)\.(?P<kind>[^.]+)\.rank(?P<rank>\d+)\.pt$")


def load_record(path: Path, *, forward: int, rank: int, tp_size: int) -> dict[str, Any]:
    match = NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected record name: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    expected = (forward, int(match["layer"]), match["tag"], match["kind"], rank)
    actual = (obj["forward"], obj["layer"], obj["tag"], obj["kind"], obj["rank"])
    if actual != expected or obj["tp_rank"] != rank or obj["tp_size"] != tp_size or obj["scope"] != {"kind": "full"}:
        raise ValueError(f"invalid or sampled record: {path}")
    value = obj["value"].contiguous()
    if list(value.shape) != obj["shape"] or str(value.dtype) != obj["dtype"]:
        raise ValueError(f"shape or dtype mismatch in {path}")
    digest = hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    if digest != obj["stored_sha256"]:
        raise ValueError(f"tensor content hash mismatch: {path}")
    return obj


def assemble_tp(reference: torch.Tensor, shards: list[torch.Tensor]) -> tuple[torch.Tensor | None, str]:
    """Return a TP tensor only for validated replicas or one clear shard axis."""
    if len(shards) != 4 or any(x.ndim != reference.ndim for x in shards):
        return None, "incomplete_or_incompatible_ranks"
    shapes = [tuple(x.shape) for x in shards]
    shape = tuple(reference.shape)
    if all(s == shape for s in shapes):
        # Byte comparison preserves signed zero and NaN payload distinctions.
        first = shards[0].contiguous().reshape(-1).view(torch.uint8)
        if any(
            x.dtype != shards[0].dtype or not torch.equal(first, x.contiguous().reshape(-1).view(torch.uint8))
            for x in shards[1:]
        ):
            return None, "replica_disagreement_or_partial_values"
        return shards[0], "replicated_identical"
    if len(set(shapes)) != 1:
        return None, "unequal_tp_shard_shapes"
    axes = [i for i, (n, local) in enumerate(zip(shape, shapes[0], strict=True)) if n != local]
    if len(axes) != 1 or axes[0] == 0 or shape[axes[0]] != 4 * shapes[0][axes[0]]:
        return None, "ambiguous_tp_layout"
    return torch.cat(shards, dim=axes[0]), f"concatenated_axis_{axes[0]}_shape_inferred"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_root", type=Path, help="Directory containing native/ and tp/rank*/")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-unverified", action="store_true", help="Diagnostic only; labels result unverified")
    args = parser.parse_args()
    root = args.capture_root
    proof = root / "trajectory_verification.json"
    verified = proof.exists() and json.loads(proof.read_text()).get("passed") is True
    if not verified and not args.allow_unverified:
        raise ValueError(f"missing passing trajectory verification: {proof}")
    with args.output.open("x") as out:
        for forward in range(6):
            native_dir = root / "native" / f"forward{forward:02d}"
            files = sorted(p for p in native_dir.glob("layer*.pt") if NAME.fullmatch(p.name))
            if not files:
                raise ValueError(f"missing native forward capture: {native_dir}")
            native_keys = {p.name.removesuffix("rank0.pt") for p in files}
            tp_keys: set[str] = set()
            for rank in range(4):
                tp_dir = root / "tp" / f"rank{rank}" / f"forward{forward:02d}"
                tp_keys.update(
                    p.name.removesuffix(f"rank{rank}.pt")
                    for p in tp_dir.glob("layer*.pt")
                    if NAME.fullmatch(p.name) and p.name.endswith(f"rank{rank}.pt")
                )
            for key in sorted(tp_keys - native_keys):
                out.write(
                    json.dumps(
                        {
                            "update": forward // 2,
                            "microbatch": forward % 2,
                            "tp_record_key": key,
                            "verified_trajectory": verified,
                            "status": "missing_native_record",
                        }
                    )
                    + "\n"
                )
            for native_path in files:
                match = NAME.fullmatch(native_path.name)
                assert match is not None
                row: dict[str, Any] = {
                    "update": forward // 2,
                    "microbatch": forward % 2,
                    "layer": int(match["layer"]),
                    "structure": match["tag"],
                    "boundary": match["kind"],
                    "verified_trajectory": verified,
                    "reference_file": str(native_path),
                }
                paths = [
                    root
                    / "tp"
                    / f"rank{rank}"
                    / f"forward{forward:02d}"
                    / (native_path.name.removesuffix("rank0.pt") + f"rank{rank}.pt")
                    for rank in range(4)
                ]
                if not all(path.exists() for path in paths):
                    row.update(
                        status="missing_tp_record", missing_ranks=[i for i, p in enumerate(paths) if not p.exists()]
                    )
                else:
                    native_record = load_record(native_path, forward=forward, rank=0, tp_size=1)
                    row["native_event_order"] = native_record.get("event_order")
                    tp_records = [load_record(path, forward=forward, rank=i, tp_size=4) for i, path in enumerate(paths)]
                    row["reference_tensor_sha256"] = native_record["stored_sha256"]
                    row["tp_tensor_sha256"] = [record["stored_sha256"] for record in tp_records]
                    ref = native_record["value"]
                    shards = [record["value"] for record in tp_records]
                    tp, layout = assemble_tp(ref, shards)
                    row["layout"] = layout
                    if tp is None:
                        row["status"] = "unresolved_layout_or_partial_values"
                    elif ref.is_floating_point() and tp.is_floating_point():
                        row.update(status="compared", metrics=compare_tensors(ref, tp))
                    elif ref.dtype == tp.dtype:
                        different = ref != tp
                        row.update(status="exact_data_comparison", mismatch_count=int(different.sum().item()))
                    else:
                        row["status"] = "unsupported_dtype"
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
