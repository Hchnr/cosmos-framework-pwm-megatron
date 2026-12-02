# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render captured FP32 TP4 iteration metrics as a Markdown report."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    with path.open() as source:
        for line in source:
            if not line.endswith("\n"):
                break
            yield json.loads(line)


def format_cell(row):
    if row is None:
        return "—"
    if row["status"] == "exact_data_comparison":
        return str(row["mismatch_count"])
    if row["status"] != "compared":
        return "未对齐"
    relative = row.get("metrics", {}).get("relative_l2")
    return "无定义" if relative is None else f"{100 * relative:.6g}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sections = []
    counts = []
    for path in (args.layers, args.states):
        groups = defaultdict(dict)
        count = 0
        for row in read_rows(path):
            if not row.get("verified_trajectory"):
                raise ValueError(f"Unverified row in {path}")
            label = row.get("layer"), row.get("structure"), row.get("boundary")
            if None in label:
                label = (-1, row.get("structure") or "未分类", row.get("boundary") or "未知边界")
            column = row["update"], row["microbatch"]
            if column in groups[label]:
                raise ValueError(f"Duplicate cell {label}, {column}")
            groups[label][column] = row
            count += 1
        sections.append(groups)
        counts.append(count)

    text = [
        "# FP32 TP4 三步相对 L2 对照",
        "",
        "| 全模型可训练参数梯度 | 第 1 步 | 第 2 步 | 第 3 步 |",
        "| --- | ---: | ---: | ---: |",
        "| 相对 L2（历史正向连续更新） | 0.029% | 0.144% | 10.92% |",
        "",
        "下表记录同坐标张量的相对 L2。MB1、MB2 分别为每步的第一、第二个微批。"
        "— 表示该格无记录，未对齐表示记录存在但比较器未能给出可靠数值，无定义表示相对误差分母为零等。"
        "优化器 step 行显示四个 TP rank 中计数不一致的个数。",
        "",
        f"本次表格读取 {counts[0]:,} 条结构边界记录、{counts[1]:,} 条参数状态记录。"
        "参数状态是离线比较的当前快照。层外模块、优化器超参数与裁剪量尚未纳入。",
        "",
        "第一个微批的第 31 层视频注意力输出三步误差为 **0.000278% → 0.02945% → 1.26174%**。"
        "第 1 层同类输出已出现放大（0.0000406% → 0.000603% → 0.00874%）。",
    ]
    for title, groups, batches in zip(("结构边界", "权重与优化器状态"), sections, ((0, 1), (None,)), strict=True):
        text.extend(("", f"## {title}"))
        columns = [(i, b) for i in range(3) for b in batches]
        labels = [f"第 {i + 1} 步" + (f" / MB{b + 1}" if b is not None else "") for i, b in columns]
        layer_now = None
        for (layer, structure, boundary), cells in sorted(groups.items()):
            if layer != layer_now:
                layer_now = layer
                title = "层外或全局" if layer < 0 else f"第 {layer + 1} 层（索引 {layer}）"
                text.extend(
                    (
                        "",
                        f"### {title}",
                        "",
                        "| 结构 | 边界 | " + " | ".join(labels) + " |",
                        "| --- | --- | " + " | ".join("---:" for _ in labels) + " |",
                    )
                )
            values = " | ".join(format_cell(cells.get(c)) for c in columns)
            text.append(f"| `{structure}` | `{boundary}` | {values} |")
    args.output.write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
