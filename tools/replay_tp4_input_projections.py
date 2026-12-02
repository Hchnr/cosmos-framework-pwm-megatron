"""Replay unique shape-matched input adapter linear calls from a TP4 capture."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    capture = root / "full_three_iter_capture_20261202"
    reference = root / "reference_full_three_iter_native_20261202"
    names = json.loads((reference / "manifest.json").read_text())["names"]

    def load(path):
        return torch.load(path, mmap=True, weights_only=True)

    results = []
    for module in ("vae2llm", "time_embedder.mlp.0"):
        calls, parameters = [], []
        for rank in (None, 0, 1, 2, 3):
            base = capture / "native" if rank is None else capture / "tp" / f"rank{rank}"
            events = {}
            for path in (base / "forward04").glob("outer.*.value.*.pt"):
                row = load(path)
                if row["module"].removeprefix("input_adapter.") == module:
                    events.setdefault(row["event"], {})[row["path"]] = row["value"]
            calls.append([event for event in events.values() if {"input.0", "output"} <= event.keys()])
            params = []
            for field in ("weight", "bias"):
                name = f"{module}.{field}"
                if name not in names:
                    params.append(None)
                elif rank is None:
                    params.append(load(reference / f"update1.parameter{names.index(name):04d}.pt")["master"])
                else:
                    directory = capture / "states/update02/pre_step" / f"rank{rank}"
                    index = json.loads((directory / "names.json").read_text()).index(f"net.{name}")
                    row = load(directory / f"parameter{index:04d}.pt")
                    assert row["axis"] is None
                    params.append(row["compute"].reshape(row["local_shape"]))
            parameters.append(params)

        for native in calls[0]:
            x, y = native["input.0"], native["output"]
            matches = [[c for c in rank_calls if torch.equal(c["input.0"], x)] for rank_calls in calls[1:]]
            if any(len(m) != 1 or m[0]["output"].shape != y.shape for m in matches):
                continue
            observed = [y] + [m[0]["output"] for m in matches]
            assert all(torch.equal(observed[1], item) for item in observed[2:])

            def linear(params):
                weight, bias = params
                return torch.nn.functional.linear(x.double(), weight.double(), None if bias is None else bias.double())

            def error(a, b):
                return float((a.double() - b.double()).norm() / y.double().norm()) * 100

            expected, actual = map(linear, parameters[:2])
            results.append(
                dict(
                    module=module,
                    shape=list(x.shape),
                    input_exact=True,
                    observed_percent=error(y, observed[1]),
                    replay_percent=error(expected, actual),
                    native_residual_percent=error(y, expected),
                    tp_residual_percent=error(observed[1], actual),
                )
            )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
