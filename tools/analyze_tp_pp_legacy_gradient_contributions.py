# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Analyze a posthashed legacy TP4 run without promoting it to acceptance evidence."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    status, status_hash = read(args.run / "tp_status.json")
    manifest, manifest_hash = read(args.manifest)
    if (
        status.get("phase") != "completed"
        or status.get("training_acceptance") is not False
        or status.get("numerical_pass") is not False
    ):
        raise ValueError("expected completed failing diagnostic run")
    if status.get("source_before") != status.get("source_after") or status.get("input_sha256") != status.get(
        "input_sha256_after"
    ):
        raise ValueError("run pre/post identity differs")
    if manifest.get("tp") != 4 or manifest.get("pp") != 1:
        raise ValueError("expected TP4 PP1 manifest")
    entries = {k: v for k, v in manifest["parameters"].items() if v.get("optimizer_fields")}
    reports, hashes = [], []
    for rank in range(4):
        report, digest = read(args.run / "tp" / f"tp.rank{rank}.json")
        if (
            digest != status["report_sha256"][rank]
            or report["rank"] != rank
            or report["canonical_bundle_manifest_sha256"] != manifest_hash
        ):
            raise ValueError(f"rank {rank} identity mismatch")
        if (
            report["tensor_parallel_size"] != 4
            or report["pipeline_parallel_size"] != 1
            or report["data_parallel_size"] != 1
            or report["updates"] != 3
        ):
            raise ValueError("unexpected topology")
        reports.append(report)
        hashes.append(digest)
    outputs = []
    for update in range(3):
        per_name = defaultdict(lambda: [0.0, 0.0])
        for report in reports:
            seen = set()
            for row in report["parameter_gradient_errors"]:
                if row["update"] != update:
                    continue
                name = row["name"]
                if name not in entries or name in seen or row["nonfinite"] or not row["reference_gradient_present"]:
                    raise ValueError("parameter coverage mismatch")
                seen.add(name)
                ref, rel = row["reference_squared_l2"], row["relative_l2"]
                if not math.isfinite(ref) or not math.isfinite(rel) or ref < 0 or rel < 0:
                    raise ValueError("invalid metric")
                divisor = 4 if entries[name]["axis"] is None else 1
                per_name[name][0] += ref / divisor
                per_name[name][1] += rel**2 * max(ref, 1e-40) / divisor
            if seen != set(entries):
                raise ValueError("incomplete parameter coverage")
        ref = math.fsum(v[0] for v in per_name.values())
        err = math.fsum(v[1] for v in per_name.values())
        relative = math.sqrt(err / ref)
        for report in reports:
            if not math.isclose(relative, report["gradient_summary"][update]["relative_l2"], rel_tol=1e-6):
                raise ValueError("global metric reconstruction failed")
        layers = defaultdict(float)
        groups = defaultdict(float)
        for name, (_, square) in per_name.items():
            m = re.search(r"\.layers\.(\d+)\.", name)
            layer = int(m.group(1)) if m else "other"
            layers[layer] += square
            group = "action" if "action" in name else "video" if "moe_gen" in name else "other"
            groups[group] += square
        state_metrics = {}
        for field in ("master", "exp_avg", "exp_avg_sq"):
            state_refs, state_errors = [], []
            for report in reports:
                seen = set()
                for row in report["parameter_state_errors"]:
                    if row["update"] != update or row["field"] != field:
                        continue
                    name = row["name"]
                    if name not in entries or name in seen:
                        raise ValueError("optimizer state coverage mismatch")
                    seen.add(name)
                    state_ref, state_rel = row["reference_squared_l2"], row["relative_l2"]
                    if (
                        not isinstance(state_ref, (int, float))
                        or not isinstance(state_rel, (int, float))
                        or not math.isfinite(state_ref)
                        or not math.isfinite(state_rel)
                        or state_ref < 0
                        or state_rel < 0
                    ):
                        raise ValueError("invalid optimizer state metric")
                    divisor = 4 if entries[name]["axis"] is None else 1
                    state_refs.append(state_ref / divisor)
                    state_errors.append(state_rel**2 * max(state_ref, 1e-40) / divisor)
                if seen != set(entries):
                    raise ValueError("incomplete optimizer state coverage")
            state_ref, state_error = math.fsum(state_refs), math.fsum(state_errors)
            state_metrics[field] = {
                "reference_squared_l2": state_ref,
                "error_squared_l2": state_error,
                "relative_l2": math.sqrt(state_error / state_ref) if state_ref else None,
            }
        outputs.append(
            {
                "update": update,
                "global_relative_l2": relative,
                "error_squared_l2": err,
                "post_update_optimizer_state": state_metrics,
                "by_layer": sorted(
                    [{"layer": k, "fraction": v / err} for k, v in layers.items()], key=lambda x: -x["fraction"]
                ),
                "by_group": {k: v / err for k, v in groups.items()},
                "top_parameters": sorted(
                    [{"name": k, "fraction": v[1] / err} for k, v in per_name.items()], key=lambda x: -x["fraction"]
                )[:30],
            }
        )
    result = {
        "scope": "historical pre-clip TP4 FP32 parameter-level squared error reconstruction",
        "training_acceptance": False,
        "limitation": "Original native GPU ownership monitoring incomplete; report hashes are pinned by the recorded TP coordinator. Parameter contributions do not establish causal origin.",
        "tp_status_sha256": status_hash,
        "bundle_manifest_sha256": manifest_hash,
        "report_sha256": hashes,
        "updates": outputs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        json.dumps(
            [
                {
                    "update": o["update"],
                    "relative_l2": o["global_relative_l2"],
                    "by_group": o["by_group"],
                    "top_layers": o["by_layer"][:5],
                    "top_parameters": o["top_parameters"][:3],
                }
                for o in outputs
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
