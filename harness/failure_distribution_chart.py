#!/usr/bin/env python3
"""Draw an absolute-count stacked bar chart from the failure-coding worksheet.

Reads failures_to_code.csv, uses final_code where set and proposed_code
otherwise, and writes a PDF (vector) and PNG. Category order is F1-F6.
Bars are horizontal and stacked by category; each label gives the count and
the within-model share, e.g. "14 (93%)". The five models are drawn on their
own scale, with the all-models aggregate on a second, wider scale.

Usage:
    python failure_distribution_chart.py \
        --csv failure_distribution/failures_to_code.csv \
        --out ../latex/media/failure_distribution
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODES = ["F1", "F2", "F3", "F4", "F5", "F6"]
COLORS = {
    "F1": "#2b6cb0",
    "F2": "#63a4d4",
    "F3": "#a6cee3",
    "F4": "#c0392b",
    "F5": "#e67e22",
    "F6": "#7b6a94",
}
ORDER = [
    "Qwen 3.5 9B",
    "GPT-OSS 20B",
    "DeepSeek chat",
    "Qwen 3.5 4B",
    "Phi-4-mini 3.8B",
]


def text_color(hex_color: str) -> str:
    red, green, blue = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    luminance = (0.299 * red + 0.587 * green + 0.114 * blue) / 255
    return "black" if luminance > 0.6 else "white"


def draw_panel(ax, rows, x_label):
    """rows: list of (label, Counter, total, reviewed). First row at top."""
    xmax = max(total for _, _, total, _ in rows)
    for index, (_, counts, total, reviewed) in enumerate(rows):
        left = 0.0
        for code in CODES:
            value = counts[code]
            if not value:
                continue
            ax.barh(
                index,
                value,
                left=left,
                color=COLORS[code],
                edgecolor="white",
                linewidth=0.5,
                height=0.6,
            )
            share = 100 * value / total
            label = f"{value} ({share:.0f}%)"
            if value >= 0.06 * xmax:
                ax.text(
                    left + value / 2,
                    index,
                    label,
                    ha="center",
                    va="center",
                    color=text_color(COLORS[code]),
                    fontsize=7.5,
                )
            else:
                ax.annotate(
                    label,
                    xy=(left + value / 2, index - 0.3),
                    xytext=(left + value / 2 + 0.04 * xmax, index - 0.72),
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.6),
                )
            left += value
        if reviewed:
            ax.text(
                total + 0.015 * xmax,
                index,
                f"{reviewed}/{total} reviewed",
                ha="left",
                va="center",
                fontsize=7.5,
                color="#555555",
            )

    ax.set_xlim(0, xmax * 1.15)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{label} (n={total})" for label, _, total, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(x_label)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("failure_distribution/failures_to_code.csv"))
    parser.add_argument("--out", type=Path, default=Path("failure_distribution/failure_distribution"))
    args = parser.parse_args()

    counts: dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()
    reviewed: Counter = Counter()
    with args.csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            code = (row.get("final_code") or "").strip().upper() or (row.get("proposed_code") or "").strip().upper()
            if code not in CODES:
                continue
            model = row["model"]
            counts[model][code] += 1
            totals[model] += 1
            if (row.get("final_code") or "").strip():
                reviewed[model] += 1

    models = [m for m in ORDER if m in totals] + sorted(m for m in totals if m not in ORDER)
    models = [m for m in models if totals[m]]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 9,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.7,
        }
    )

    model_rows = [(m, counts[m], totals[m], reviewed[m]) for m in models]
    grand = Counter()
    for m in models:
        grand.update(counts[m])
    grand_total = sum(totals.values())
    all_rows = [("All models", grand, grand_total, sum(reviewed.values()))]
    rows = model_rows + all_rows

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    draw_panel(ax, rows, "Number of failed trials")
    ax.axhline(len(rows) - 1.5, color="#bbbbbb", linewidth=0.7)
    tick_labels = ax.get_yticklabels()
    tick_labels[-1].set_fontweight("bold")
    fig.subplots_adjust(top=0.88)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in CODES]
    labels = [c if any(counts[m][c] for m in models) else f"{c} (0)" for c in CODES]
    legend = fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(CODES),
        frameon=False,
        fontsize=8.5,
        handlelength=1.0,
        columnspacing=1.4,
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    xlabel_box = ax.xaxis.label.get_window_extent(renderer)
    axes_box = ax.get_window_extent(renderer)
    if legend_box.overlaps(xlabel_box):
        raise SystemExit("Figure layout error: legend overlaps the axis label")
    if legend_box.y0 < axes_box.y1:
        raise SystemExit("Figure layout error: legend overlaps the plot area")
    text_boxes = [
        (text.get_text(), text.get_window_extent(renderer))
        for text in ax.texts
        if text.get_text().strip()
    ]
    for i in range(len(text_boxes)):
        for j in range(i + 1, len(text_boxes)):
            if text_boxes[i][1].overlaps(text_boxes[j][1]):
                raise SystemExit(
                    f"Figure layout error: labels overlap: {text_boxes[i][0]!r} and {text_boxes[j][0]!r}"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = args.out.with_suffix(".pdf")
    png_path = args.out.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Wrote {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
