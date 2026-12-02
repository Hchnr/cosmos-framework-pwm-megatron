# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Elementwise diagnostics for tensors already aligned to the same coordinates.

Metrics compare finite pairs only; nonfinite counts and omitted-pair counts are
always reported. No tolerance or correctness verdict is inferred here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch


def compare_tensors(reference: torch.Tensor, actual: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, Any]:
    """Compare full tensors in matching global coordinates, without sampling."""
    if reference.shape != actual.shape:
        raise ValueError(f"shape mismatch: {tuple(reference.shape)} != {tuple(actual.shape)}")
    if reference.is_complex() or actual.is_complex():
        raise TypeError("complex tensors are not supported")
    reference = reference.detach().cpu().contiguous()
    actual = actual.detach().cpu().contiguous()
    if not (reference.is_floating_point() and actual.is_floating_point()):
        raise TypeError("both tensors must be floating-point")
    if mask is None:
        included = torch.ones_like(reference, dtype=torch.bool)
    else:
        if mask.dtype != torch.bool:
            raise TypeError("mask must be boolean")
        mask = mask.detach().cpu()
        if mask.ndim < reference.ndim and tuple(mask.shape) == tuple(reference.shape[: mask.ndim]):
            mask = mask.reshape(*mask.shape, *((1,) * (reference.ndim - mask.ndim)))
        try:
            included = torch.broadcast_to(mask, reference.shape)
        except RuntimeError as exc:
            raise ValueError("mask cannot broadcast to tensor shape") from exc
    finite_ref = torch.isfinite(reference)
    finite_actual = torch.isfinite(actual)
    finite_pair = included & finite_ref & finite_actual
    count = reference.numel()
    included_count = int(included.sum().item())
    valid_count = int(finite_pair.sum().item())
    result: dict[str, Any] = {
        "shape": list(reference.shape),
        "reference_dtype": str(reference.dtype),
        "actual_dtype": str(actual.dtype),
        "element_count": count,
        "included_element_count": included_count,
        "masked_element_count": count - included_count,
        "finite_pair_count": valid_count,
        "omitted_nonfinite_pair_count": included_count - valid_count,
        "reference_nan_count": int((torch.isnan(reference) & included).sum().item()),
        "actual_nan_count": int((torch.isnan(actual) & included).sum().item()),
        "reference_inf_count": int((torch.isinf(reference) & included).sum().item()),
        "actual_inf_count": int((torch.isinf(actual) & included).sum().item()),
        "bitwise_equal_ratio": None,
    }
    if reference.dtype == actual.dtype and included_count:
        width = reference.element_size()
        a = reference.reshape(-1).view(torch.uint8).reshape(-1, width)
        b = actual.reshape(-1).view(torch.uint8).reshape(-1, width)
        result["bitwise_equal_ratio"] = float((a == b).all(dim=1)[included.reshape(-1)].double().mean().item())
    keys = (
        "reference_norm",
        "actual_norm",
        "norm_ratio",
        "difference_norm",
        "relative_l2",
        "cosine_similarity",
        "cosine_distance",
        "max_abs_diff",
        "mean_abs_diff",
        "abs_diff_p50",
        "abs_diff_p90",
        "abs_diff_p99",
        "max_abs_index",
        "reference_at_max_abs",
        "actual_at_max_abs",
        "reference_zero_count",
        "actual_zero_count",
        "sign_mismatch_count",
        "sign_mismatch_ratio",
    )
    result.update(dict.fromkeys(keys))
    if not valid_count:
        return result
    ref = reference.reshape(-1)[finite_pair.reshape(-1)].double().numpy()
    obs = actual.reshape(-1)[finite_pair.reshape(-1)].double().numpy()
    delta = obs - ref
    abs_delta = np.abs(delta)
    ref_norm = float(np.linalg.norm(ref))
    obs_norm = float(np.linalg.norm(obs))
    diff_norm = float(np.linalg.norm(delta))
    # Exact percentiles over all finite pairs; no row sampling.
    p50, p90, p99 = (float(x) for x in np.percentile(abs_delta, (50, 90, 99)))
    index_in_valid = int(np.argmax(abs_delta))
    flat_index = int(torch.nonzero(finite_pair.reshape(-1), as_tuple=False)[index_in_valid].item())
    index = [int(i) for i in np.unravel_index(flat_index, tuple(reference.shape))] if reference.ndim else []
    sign_mismatch = int(np.count_nonzero(((ref < 0) & (obs > 0)) | ((ref > 0) & (obs < 0))))
    cosine = float(np.dot(ref, obs) / (ref_norm * obs_norm)) if ref_norm and obs_norm else None
    # Roundoff can move a mathematically bounded cosine just outside [-1, 1].
    if cosine is not None:
        cosine = max(-1.0, min(1.0, cosine))
    result.update(
        reference_norm=ref_norm,
        actual_norm=obs_norm,
        norm_ratio=obs_norm / ref_norm if ref_norm else None,
        difference_norm=diff_norm,
        relative_l2=diff_norm / ref_norm if ref_norm else None,
        cosine_similarity=cosine,
        cosine_distance=1.0 - cosine if cosine is not None else None,
        max_abs_diff=float(abs_delta[index_in_valid]),
        mean_abs_diff=float(abs_delta.mean()),
        abs_diff_p50=p50,
        abs_diff_p90=p90,
        abs_diff_p99=p99,
        max_abs_index=index,
        reference_at_max_abs=float(ref[index_in_valid]),
        actual_at_max_abs=float(obs[index_in_valid]),
        reference_zero_count=int(np.count_nonzero(ref == 0)),
        actual_zero_count=int(np.count_nonzero(obs == 0)),
        sign_mismatch_count=sign_mismatch,
        sign_mismatch_ratio=sign_mismatch / valid_count,
    )
    if not all(math.isfinite(x) for x in (ref_norm, obs_norm, diff_norm, p50, p90, p99)):
        raise OverflowError("finite tensor values overflowed a float64 metric")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--key", default=None, help="Shared dictionary key containing the tensor")
    parser.add_argument(
        "--mask", type=Path, default=None, help="Optional boolean tensor (or dictionary with key 'mask')"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = torch.load(args.reference, map_location="cpu", weights_only=True)
    actual = torch.load(args.actual, map_location="cpu", weights_only=True)
    if args.key is not None:
        reference, actual = reference[args.key], actual[args.key]
    if not isinstance(reference, torch.Tensor) or not isinstance(actual, torch.Tensor):
        raise TypeError("inputs must be tensors, or dictionaries selected with --key")
    mask = torch.load(args.mask, map_location="cpu", weights_only=True) if args.mask else None
    if isinstance(mask, dict):
        mask = mask["mask"]

    def identify(path: Path | None) -> dict[str, str] | None:
        if path is None:
            return None
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        return {"path": str(path.resolve()), "sha256": digest.hexdigest()}

    result = compare_tensors(reference, actual, mask)
    result["provenance"] = {
        "reference": identify(args.reference),
        "actual": identify(args.actual),
        "mask": identify(args.mask),
        "tensor_key": args.key,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
