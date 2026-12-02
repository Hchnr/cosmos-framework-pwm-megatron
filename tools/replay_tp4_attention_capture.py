"""Replay the captured first-layer video attention in a common FP64 implementation."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention


def replay(root: Path, forward: int, layer: int = 0):
    def load(field, rank=None):
        directory = root / "native" if rank is None else root / "tp" / f"rank{rank}"
        path = directory / f"forward{forward:02d}" / f"layer{layer:02d}.attention_call1.{field}.rank{rank or 0}.pt"
        return torch.load(path, map_location="cpu", weights_only=True)["value"]

    fields = ("query", "key", "value", "output")
    native = {field: load(field) for field in fields}
    tp = {
        field: torch.cat([load(field, rank) for rank in range(4)], dim=-1 if field == "output" else 1)
        for field in fields
    }
    assert all(native[field].shape == tp[field].shape for field in fields)
    mask = load("mask")
    if not all(torch.equal(mask, load("mask", rank)) for rank in range(4)):
        raise ValueError("Attention masks differ")

    def attention(data):
        q, k, v = (data[field].double().transpose(0, 1)[None] for field in fields[:3])
        output = scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None], enable_gqa=True)
        return output[0].transpose(0, 1).flatten(1)

    expected, actual = attention(native), attention(tp)
    baseline = native["output"].double()
    denominator = baseline.norm()

    def error(a, b):
        return float((a - b).norm() / denominator) * 100

    def gradients(data, dy):
        inputs = {field: data[field].double().requires_grad_() for field in fields[:3]}
        return torch.autograd.grad(attention(inputs), tuple(inputs.values()), dy.double())

    dy0 = load("output_dgrad")
    dy1 = torch.cat([load("output_dgrad", rank) for rank in range(4)], dim=-1)
    cases = [
        gradients(data, dy)
        for data, dy in (
            (native, dy0),
            (tp, dy1),
            (native, dy1),
            (tp, dy0),
        )
    ]
    backward = {}
    for field, (g0, g1, upstream, activations) in zip(fields[:3], zip(*cases, strict=True), strict=True):
        d0 = load(f"{field}_dgrad")
        d1 = torch.cat([load(f"{field}_dgrad", rank) for rank in range(4)], dim=1)
        denom = d0.double().norm()
        backward[f"{field}_gradient_percent"] = {
            key: float((a.double() - b.double()).norm() / denom) * 100
            for key, a, b in (
                ("observed", d0, d1),
                ("replayed", g0, g1),
                ("native_residual", d0, g0),
                ("tp_residual", d1, g1),
                ("upstream_only", g0, upstream),
                ("activations_only", g0, activations),
            )
        }

    token0_norm = baseline[0].norm()

    def token0_error(a, b):
        return float((a[0] - b[0]).norm() / token0_norm) * 100

    return {
        **backward,
        "token0_percent": {
            "observed": token0_error(baseline, tp["output"]),
            "replayed": token0_error(expected, actual),
            **{field: token0_error(expected, attention({**native, field: tp[field]})) for field in fields[:3]},
        },
        "forward": forward,
        "mask_equal": True,
        "observed_percent": error(baseline, tp["output"]),
        "replayed_percent": error(expected, actual),
        "native_residual_percent": error(baseline, expected),
        "tp_residual_percent": error(tp["output"], actual),
        "single_input_percent": {
            field: error(expected, attention({**native, field: tp[field]})) for field in fields[:3]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps([replay(args.capture, f, args.layer) for f in (2, 3, 4, 5)], indent=2))
