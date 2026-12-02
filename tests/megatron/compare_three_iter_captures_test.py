# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from tools.compare_three_iter_captures import assemble_tp


def test_reassembles_unambiguous_channel_shards():
    reference = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    shards = list(reference.split(3, dim=1))
    actual, layout = assemble_tp(reference, shards)
    assert layout == "concatenated_axis_1_shape_inferred"
    assert torch.equal(actual, reference)


def test_refuses_differing_replicas_and_ambiguous_token_splits():
    reference = torch.ones(8, 4)
    actual, reason = assemble_tp(reference, [reference, reference, reference, reference + 1])
    assert actual is None
    assert reason == "replica_disagreement_or_partial_values"
    actual, reason = assemble_tp(reference, list(reference.split(2, dim=0)))
    assert actual is None
    assert reason == "ambiguous_tp_layout"


def test_cli_reports_global_metrics_and_unmatched_records(tmp_path: Path):
    reference = torch.arange(24, dtype=torch.float32).reshape(2, 12)

    def write(directory: Path, forward: int, rank: int, tp_size: int, tag: str, value: torch.Tensor):
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        torch.save(
            {
                "forward": forward,
                "layer": 0,
                "tag": tag,
                "kind": "output",
                "rank": rank,
                "tp_rank": rank,
                "tp_size": tp_size,
                "scope": {"kind": "full"},
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "stored_sha256": digest,
                "value": value,
            },
            directory / f"layer00.{tag}.output.rank{rank}.pt",
        )

    for forward in range(6):
        write(tmp_path / "native" / f"forward{forward:02d}", forward, 0, 1, "linear", reference)
        for rank, shard in enumerate(reference.split(3, dim=1)):
            if forward == 2 and rank == 1:
                shard = shard + 1
            directory = tmp_path / "tp" / f"rank{rank}" / f"forward{forward:02d}"
            write(directory, forward, rank, 4, "linear", shard)
            if forward == 2:
                write(directory, forward, rank, 4, "extra", shard)
    output = tmp_path / "metrics.jsonl"
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.compare_three_iter_captures",
            str(tmp_path),
            "--allow-unverified",
            "--output",
            str(output),
        ],
        check=True,
        env=environment,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    compared = [row for row in rows if row["status"] == "compared"]
    assert len(compared) == 6
    assert all(row["verified_trajectory"] is False for row in rows)
    assert (
        next(row for row in compared if row["update"] == 1 and row["microbatch"] == 0)["metrics"]["max_abs_diff"] == 1
    )
    assert sum(row["status"] == "missing_native_record" for row in rows) == 1
    svg = tmp_path / "atlas.svg"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.render_three_iter_atlas",
            str(output),
            "--allow-unverified",
            "--output",
            str(svg),
        ],
        check=True,
        env=environment,
    )
    contents = svg.read_text()
    assert "Iter 1 / MB 0" in contents
    assert "Iter 3 / MB 1" in contents
    assert "L00  linear  /  output" in contents
