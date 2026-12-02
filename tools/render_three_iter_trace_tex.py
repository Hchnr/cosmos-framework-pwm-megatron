"""Render verified capture metrics in iteration and computation order."""

import argparse
from pathlib import Path

from render_three_iter_trace_table import read_rows

HEADER = r"""
\documentclass[UTF8,fontset=none,a4paper,10pt]{ctexart}
\setCJKmainfont[BoldFont=FandolSong-Bold.otf]{FandolSong-Regular.otf}
\usepackage[landscape,margin=1.4cm]{geometry}
\usepackage{longtable,booktabs,xcolor,array}
\definecolor{focus}{HTML}{A11A1A}
\begin{document}
\section*{FP32 TP4 三次更新数值轨迹}
每行是一处张量边界。相对 L2 以原生张量为分母。深红粗体标记全模型梯度、关键视频注意力出口和误差至少 1\% 的边界。
前向按调用顺序排列；反向按层与对应前向边界倒序排列，层内顺序为图的近似，未记录反向 hook 的执行时刻。
步前状态取更新使用的参数快照。步后含更新量。优化器 step 显示不一致的 rank 数量。
\par\medskip
\small
\begin{longtable}{@{}p{0.8cm}p{2.6cm}p{1.1cm}p{11cm}p{5cm}r@{}}
\toprule
迭代 & 阶段 & 层 & 模块或参数 & 边界 & 相对 L2 或计数 \\
\midrule
\endfirsthead
\toprule
迭代 & 阶段 & 层 & 模块或参数 & 边界 & 相对 L2 或计数 \\
\midrule
\endhead
\bottomrule
\endfoot
"""


def escape(value):
    special = {
        "_": r"\_\allowbreak{}",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "\\": r"\textbackslash{}",
        ".": r".\allowbreak{}",
    }
    return "".join(special.get(c, c) for c in str(value))


def order(row):
    step = row["update"]
    batch = row["microbatch"]
    layer = row.get("layer") if row.get("layer") is not None else -1
    boundary = row["boundary"]
    event = row.get("native_event_order") or 0
    if batch is not None:
        backward = "dgrad" in boundary
        return step, 1 + 2 * batch + backward, -layer if backward else layer, -event if backward else event
    phase = 0 if boundary.startswith("pre_step.") else 5 if boundary.startswith("pre_clip.") else 6
    if row["structure"] == "全模型可训练参数":
        return step, 5, -2, 0
    return step, phase, layer, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    layers, states = (list(read_rows(path)) for path in (args.layers, args.states))
    rows = layers + states
    if any(not row.get("verified_trajectory") for row in rows):
        raise ValueError("Unverified capture")
    rows += [
        dict(
            update=i,
            microbatch=None,
            layer=-1,
            structure="全模型可训练参数",
            boundary="裁剪前梯度（历史对照）",
            status="compared",
            metrics={"relative_l2": value / 100},
        )
        for i, value in enumerate((0.029, 0.144, 10.92))
    ]
    phases = ("步前状态", "MB1 前向", "MB1 反向", "MB2 前向", "MB2 反向", "裁剪前梯度", "步后更新")
    with args.output.open("w") as output:
        output.write(
            HEADER.replace(
                r"\small",
                (
                    f"结构记录 {len(layers):,} 条，状态记录 {len(states):,} 条。"
                    r"状态比较尚为快照；未对齐表示无法安全比较，表中未收录层外模块和优化器超参数。\par\medskip"
                    "\n" + r"\small"
                ),
            )
        )
        previous = None
        for row in sorted(rows, key=order):
            step, phase, *_ = order(row)
            if previous is not None and previous != (step, phase):
                output.write(r"\midrule" + "\n")
            previous = step, phase
            layer = row.get("layer")
            structure, boundary = row["structure"], row["boundary"]
            relative = (row.get("metrics") or {}).get("relative_l2")
            if row["status"] == "exact_data_comparison":
                value = str(row["mismatch_count"])
            elif row["status"] != "compared":
                value = "未对齐"
            else:
                value = "无定义" if relative is None else f"{100 * relative:.6g}%"
            focus = (
                structure == "全模型可训练参数"
                or relative is not None
                and relative >= 0.01
                or structure == "attention_call1"
                and boundary == "output"
                and layer in (0, 30)
            )
            cells = list(
                map(
                    escape,
                    (
                        step + 1,
                        phases[phase],
                        layer + 1 if layer is not None and layer >= 0 else "—",
                        structure or "—",
                        boundary or "—",
                        value,
                    ),
                )
            )
            if focus:
                cells[-1] = r"\textcolor{focus}{\textbf{" + cells[-1] + "}}"
            output.write(" & ".join(cells) + r" \\" + "\n")
        output.write("\\end{longtable}\n\\end{document}\n")


if __name__ == "__main__":
    main()
