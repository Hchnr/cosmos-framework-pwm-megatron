# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare per-parameter TP4 state snapshots to a verified native trajectory.

Records are processed one parameter at a time. Partial or overlapping local
optimizer fragments are explicitly reported rather than silently reshaped.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import torch

from tools.tensor_numerical_metrics import compare_tensors


def reassemble(
    expected_shape: tuple[int, ...], records: list[dict[str, Any]], field: str, expected_axis: int | None
) -> tuple[torch.Tensor | None, str]:
    """Reassemble TP4 only when all flattened optimizer fragments are complete."""
    if len(records) != 4 or any(field not in record for record in records):
        return None, "missing_field_or_rank"
    local = []
    for rank, record in enumerate(records):
        if record["rank"] != rank or record["local_flat_start"] != 0:
            return None, "partial_or_misordered_optimizer_fragment"
        shape = tuple(record["local_shape"])
        value = record[field]
        if not isinstance(value, torch.Tensor) or record["local_flat_end"] != math.prod(shape):
            return None, "partial_or_misordered_optimizer_fragment"
        if value.numel() != math.prod(shape):
            return None, "fragment_shape_mismatch"
        local.append(value.reshape(shape))
    if any(r["axis"] != expected_axis for r in records):
        return None, "inconsistent_partition_axis"
    if expected_axis is None:
        if any(tuple(x.shape) != expected_shape for x in local):
            return None, "replicated_parameter_shape_mismatch"
        first = local[0].contiguous().reshape(-1).view(torch.uint8)
        if any(
            x.dtype != local[0].dtype or not torch.equal(first, x.contiguous().reshape(-1).view(torch.uint8))
            for x in local[1:]
        ):
            return None, "replicated_parameter_disagreement"
        return local[0], "replicated_identical"
    if not isinstance(expected_axis, int) or not 0 <= expected_axis < len(expected_shape):
        return None, "invalid_partition_axis"
    offset = 0
    for record, value in zip(records, local, strict=True):
        if record["shard_offset"] != offset or any(
            size != expected_shape[i] for i, size in enumerate(value.shape) if i != expected_axis
        ):
            return None, "partition_offset_or_shape_mismatch"
        offset += value.shape[expected_axis]
    if offset != expected_shape[expected_axis]:
        return None, "partition_coverage_mismatch"
    return torch.cat(local, dim=expected_axis), f"concatenated_axis_{expected_axis}_manifest_verified"


def initial_native(bundle: Path, entry: dict[str, Any], field: str) -> torch.Tensor:
    bundle_field = "master_param" if field in ("master", "compute") else field
    shards = sorted(entry["shards"], key=lambda row: row["offset"])
    tensors = [torch.load(bundle / s["path"], weights_only=False, mmap=True)["state"][bundle_field] for s in shards]
    if entry["axis"] is None:
        if len(tensors) != 1:
            raise ValueError("initial replicated bundle has unexpected shards")
        return tensors[0].float()
    return torch.cat(tensors, dim=entry["axis"]).float()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_root", type=Path)
    parser.add_argument("native_reference", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    proof = args.capture_root / "trajectory_verification.json"
    if not proof.exists() or json.loads(proof.read_text()).get("passed") is not True:
        raise ValueError("trajectory verification has not passed")
    manifest = json.loads((args.native_reference / "manifest.json").read_text())
    if manifest.get("native_optimizer") != "native_cuda" or not manifest.get("gpu_leaf_reference"):
        raise ValueError("native FP32 model/master equivalence has not been established for this reference")
    bundle_manifest = json.loads((args.bundle / "manifest.json").read_text())["parameters"]
    names = [f"net.{name}" for name in manifest["names"]]
    indices = {}
    for update in range(3):
        for phase in ("pre_step", "post_step"):
            for rank in range(4):
                directory = args.capture_root / "states" / f"update{update:02d}" / phase / f"rank{rank}"
                listed = json.loads((directory / "names.json").read_text())
                if len(listed) != len(set(listed)) or set(listed) != set(names):
                    raise ValueError(f"unexpected parameter coverage: {directory}")
                indices[update, phase, rank] = {name: i for i, name in enumerate(listed)}
    with args.output.open("x") as output:
        for index, name in enumerate(names):
            entry = bundle_manifest[name]
            layer_match = re.search(r"\.layers\.(\d+)\.", name)
            layer = int(layer_match.group(1)) if layer_match else -1
            for update in range(3):
                native_after = torch.load(
                    args.native_reference / f"update{update}.parameter{index:04d}.pt",
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
                native_before = (
                    torch.load(
                        args.native_reference / f"update{update - 1}.parameter{index:04d}.pt",
                        map_location="cpu",
                        weights_only=True,
                        mmap=True,
                    )
                    if update
                    else None
                )
                tp_records = {}
                for phase in ("pre_step", "post_step"):
                    records = []
                    for rank in range(4):
                        directory = args.capture_root / "states" / f"update{update:02d}" / phase / f"rank{rank}"
                        path = directory / f"parameter{indices[update, phase, rank][name]:04d}.pt"
                        item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                        if (item["name"], item["update"], item["phase"]) != (name, update, phase):
                            raise ValueError(f"state identity mismatch: {path}")
                        records.append(item)
                    tp_records[phase] = records
                reconstructed = {}
                for phase in ("pre_step", "post_step"):
                    for field in ("compute", "master", "exp_avg", "exp_avg_sq"):
                        if phase == "pre_step" and native_before is None:
                            reference = initial_native(args.bundle, entry, field)
                        else:
                            source = native_before if phase == "pre_step" else native_after
                            reference = source["master" if field == "compute" else field]
                        actual, layout = reassemble(tuple(reference.shape), tp_records[phase], field, entry["axis"])
                        record = {
                            "verified_trajectory": True,
                            "update": update,
                            "microbatch": None,
                            "layer": layer,
                            "structure": name,
                            "boundary": f"{phase}.{field}",
                            "layout": layout,
                            "native_compute_source": "FP32 native optimizer parameter (no separate master)",
                        }
                        if actual is None:
                            record["status"] = "unresolved_layout_or_partial_values"
                        else:
                            record.update(status="compared", metrics=compare_tensors(reference, actual))
                            if field in ("compute", "master"):
                                reconstructed[phase, field] = (reference, actual)
                        output.write(json.dumps(record, allow_nan=False) + "\n")
                    if phase == "pre_step" and native_before is None:
                        first_shard = min(entry["shards"], key=lambda shard: shard["offset"])
                        native_step = torch.load(args.bundle / first_shard["path"], weights_only=False, mmap=True)[
                            "hyperparameters"
                        ]["step"]
                    else:
                        native_step = (native_before if phase == "pre_step" else native_after)["step"]
                    native_step = int(native_step.item()) if isinstance(native_step, torch.Tensor) else int(native_step)
                    tp_steps = [int(item["step"]) for item in tp_records[phase]]
                    step_record = {
                        "verified_trajectory": True,
                        "update": update,
                        "microbatch": None,
                        "layer": layer,
                        "structure": name,
                        "boundary": f"{phase}.optimizer_step",
                        "reference_step": native_step,
                        "tp_steps": tp_steps,
                        "status": "exact_data_comparison",
                        "mismatch_count": sum(step != native_step for step in tp_steps),
                    }
                    output.write(json.dumps(step_record, allow_nan=False) + "\n")
                for field in ("compute", "master"):
                    before, after = reconstructed.get(("pre_step", field)), reconstructed.get(("post_step", field))
                    record = {
                        "verified_trajectory": True,
                        "update": update,
                        "microbatch": None,
                        "layer": layer,
                        "structure": name,
                        "boundary": f"update_delta.{field}",
                    }
                    if before is None or after is None:
                        record["status"] = "unresolved_layout_or_partial_values"
                    else:
                        native_delta = after[0].double() - before[0].double()
                        tp_delta = after[1].double() - before[1].double()
                        record.update(status="compared", metrics=compare_tensors(native_delta, tp_delta))
                    output.write(json.dumps(record, allow_nan=False) + "\n")
                ref_gradient = native_after.get("gradient")
                record = {
                    "verified_trajectory": True,
                    "update": update,
                    "microbatch": None,
                    "layer": layer,
                    "structure": name,
                    "boundary": "pre_clip.gradient",
                }
                if ref_gradient is None:
                    record["status"] = "reference_gradient_absent"
                else:
                    actual, layout = reassemble(
                        tuple(ref_gradient.shape), tp_records["pre_step"], "gradient", entry["axis"]
                    )
                    record["layout"] = layout
                    if actual is None:
                        record["status"] = "unresolved_layout_or_partial_values"
                    else:
                        record.update(status="compared", metrics=compare_tensors(ref_gradient, actual))
                output.write(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
