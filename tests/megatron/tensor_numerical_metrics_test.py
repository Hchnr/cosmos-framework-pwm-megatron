# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest
import torch

from tools.tensor_numerical_metrics import compare_tensors


def test_metrics_locate_and_quantify_elementwise_differences():
    ref = torch.tensor([[1.0, -2.0], [0.0, 4.0]])
    actual = torch.tensor([[2.0, 2.0], [0.0, 3.0]])
    result = compare_tensors(ref, actual)
    json.dumps(result, allow_nan=False)
    assert result["max_abs_index"] == [0, 1]
    assert result["max_abs_diff"] == 4.0
    assert result["mean_abs_diff"] == 1.5
    assert result["abs_diff_p50"] == 1.0
    assert result["relative_l2"] == pytest.approx(math.sqrt(18 / 21))
    assert result["norm_ratio"] == pytest.approx(math.sqrt(17 / 21))
    assert result["cosine_similarity"] == pytest.approx(10 / math.sqrt(21 * 17))
    assert result["sign_mismatch_ratio"] == 0.25
    assert result["bitwise_equal_ratio"] == 0.25


def test_nonfinite_zero_reference_and_signed_zero_are_explicit():
    ref = torch.tensor([0.0, -0.0, float("nan"), float("inf")])
    actual = torch.tensor([0.0, 0.0, float("nan"), float("-inf")])
    result = compare_tensors(ref, actual)
    assert result["finite_pair_count"] == 2
    assert result["omitted_nonfinite_pair_count"] == 2
    assert result["reference_nan_count"] == result["actual_nan_count"] == 1
    assert result["reference_inf_count"] == result["actual_inf_count"] == 1
    assert result["relative_l2"] is None
    assert result["cosine_similarity"] is None
    assert result["difference_norm"] == 0
    assert result["bitwise_equal_ratio"] == 0.5


def test_mismatched_shapes_and_dtypes_do_not_fake_bitwise_equality():
    with pytest.raises(ValueError, match="shape mismatch"):
        compare_tensors(torch.ones(2), torch.ones(3))
    result = compare_tensors(torch.ones(2), torch.ones(2, dtype=torch.float64))
    assert result["relative_l2"] == 0
    assert result["bitwise_equal_ratio"] is None


def test_prefix_mask_excludes_padding_and_preserves_original_index():
    reference = torch.tensor([[1.0, 2.0], [float("nan"), 7.0], [3.0, 4.0]])
    actual = torch.tensor([[1.0, 3.0], [10.0, -9.0], [3.0, 4.0]])
    result = compare_tensors(reference, actual, torch.tensor([True, False, True]))
    assert result["included_element_count"] == 4
    assert result["masked_element_count"] == 2
    assert result["reference_nan_count"] == 0
    assert result["max_abs_index"] == [0, 1]
    assert result["bitwise_equal_ratio"] == 0.75
