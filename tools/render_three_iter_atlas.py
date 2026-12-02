# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a single zoomable SVG atlas from verified three-update tensor metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, nargs="+", help="Layer/state comparison JSONL files")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metric", default="relative_l2")
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args()
    # Avoid turning potentially millions of glyphs into paths; retain selectable text.
    matplotlib.rcParams["svg.fonttype"] = "none"
    records = []
    for path in args.metrics:
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                if row.get("layer") is None or row.get("structure") is None or row.get("boundary") is None:
                    continue
                if not row.get("verified_trajectory") and not args.allow_unverified:
                    raise ValueError("atlas refuses unverified trajectory metrics")
                records.append(row)
    if not records:
        raise ValueError("no drawable records")
    # Layer/structure/boundary are explicit; state records use a separate column
    # because an optimizer update is not a microbatch activation.
    names = {(r["layer"], r["structure"], r["boundary"]) for r in records}
    event = {}
    for r in records:
        key = (r["layer"], r["structure"], r["boundary"])
        order = r.get("native_event_order")
        if isinstance(order, int):
            event[key] = min(order, event.get(key, order))
    names = sorted(names, key=lambda k: (k[0], event.get(k, 10**12), k[1], k[2]))
    row_index = {name: i for i, name in enumerate(names)}
    values = np.full((len(names), 9), np.nan)
    labels: dict[tuple[int, int], str] = {}
    seen = set()
    percent = args.metric == "relative_l2"
    for record in records:
        update, mb = record.get("update"), record.get("microbatch")
        if update not in (0, 1, 2) or mb not in (None, 0, 1):
            continue
        i = row_index[(record["layer"], record["structure"], record["boundary"])]
        j = update * 3 + (2 if mb is None else mb)
        if (i, j) in seen:
            raise ValueError(f"duplicate atlas cell: {record['layer']} {record['structure']} {record['boundary']}")
        seen.add((i, j))
        metric = (record.get("metrics") or {}).get(args.metric)
        if record.get("status") == "compared" and isinstance(metric, (int, float)) and math.isfinite(metric):
            display = metric * 100 if percent else metric
            values[i, j] = max(display, 1e-20)
            labels[i, j] = "0" if display == 0 else f"{display:.3g}"
        else:
            labels[i, j] = "—"
    finite = values[np.isfinite(values)]
    positive = finite[finite > 1e-20]
    vmin = max(float(positive.min()) if positive.size else 1e-12, 1e-20)
    vmax = max(float(positive.max()) if positive.size else 1, vmin * 1.01)
    # SVG has no raster-size limit; each row remains independently selectable.
    fig, ax = plt.subplots(figsize=(22, max(12, len(names) * 0.19)))
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#e6e6e6")
    ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
    ax.set_yticks(range(len(names)), [f"L{layer:02d}  {name}  /  {kind}" for layer, name, kind in names], fontsize=5)
    ax.set_xticks(range(9), [f"Iter {i} / {part}" for i in (1, 2, 3) for part in ("MB 0", "MB 1", "state")])
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, rotation=45, labelsize=9)
    ax.tick_params(axis="y", length=0)
    for (i, j), label in labels.items():
        color = "#222222" if label == "—" else "white"
        ax.text(j, i, label, ha="center", va="center", color=color, fontsize=4.6)
    for i in (2.5, 5.5):
        ax.axvline(i, color="white", linewidth=1.2)
    ax.set_title(
        f"Native vs TP4 — {args.metric}{' (%)' if percent else ''}\n"
        "Gray / —: absent, undefined, or incompatible layout; see metrics JSONL for status and all metrics",
        pad=35,
    )
    # Tight bounding boxes on a multi-thousand-row SVG can consume excessive memory.
    fig.subplots_adjust(left=0.38, right=0.99, top=0.999, bottom=0.001)
    fig.savefig(args.output, format="svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
