# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tools.compare_three_iter_states import reassemble


def test_state_reassembly_uses_manifest_axis_and_offsets():
    reference = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    records = []
    for rank, value in enumerate(reference.split(2, dim=0)):
        records.append(
            {
                "rank": rank,
                "axis": 0,
                "shard_offset": rank * 2,
                "local_shape": value.shape,
                "local_flat_start": 0,
                "local_flat_end": value.numel(),
                "master": value.flatten(),
            }
        )
    actual, reason = reassemble(tuple(reference.shape), records, "master", 0)
    assert reason == "concatenated_axis_0_manifest_verified"
    assert torch.equal(actual, reference)
    records[1]["shard_offset"] = 0
    actual, reason = reassemble(tuple(reference.shape), records, "master", 0)
    assert actual is None
    assert reason == "partition_offset_or_shape_mismatch"


def test_state_reassembly_rejects_partial_optimizer_fragments():
    records = [
        {
            "rank": rank,
            "axis": None,
            "local_shape": (4,),
            "local_flat_start": 1,
            "local_flat_end": 4,
            "master": torch.ones(3),
        }
        for rank in range(4)
    ]
    actual, reason = reassemble((4,), records, "master", None)
    assert actual is None
    assert reason == "partial_or_misordered_optimizer_fragment"
