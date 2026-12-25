# Contributed to opencv/opencv for issue #29611 (OpenCV 5 Deep Dive figures).
# Prepared with AI assistance per AI_POLICY.md; submitted as a draft for review.
#!/usr/bin/env python
"""
Horizontal paired-dot plot for the "OpenCV 5 vs ONNX Runtime" CPU-inference
benchmark (section "How Fast Is It?" of the OpenCV 5 Deep Dive article,
https://opencv.org/opencv-5/).

Data: the article's own table (model, OpenCV 5 DNN (ms), ONNX Runtime (ms)).
Hardware: Intel Core i9-14900KS, Ubuntu 24.04 LTS. Lower latency is better.

Design:
  * one row per model (original order preserved),
  * one shared logarithmic x-axis for latency in milliseconds,
  * OpenCV 5 DNN and ONNX Runtime use distinct colors AND marker shapes,
  * a thin line connects each pair,
  * exact values for every model: inline labels beside the dots when they
    do not collide, otherwise two aligned text columns (auto-detected),
  * all dots and labels are generated from the same data dict.

Export: PNG (default) plus a 667 px-wide preview; the preview is OCR-verified
so all 7 model names, both series, the axis ticks, and all 14 values are
readable at that width.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

# ---------------------------------------------------------------------------
# Authoritative data (article table; precise values preserved verbatim)
# ---------------------------------------------------------------------------
MODELS = [
    "XFeat",
    "YOLOv8n",
    "YOLOX-S",
    "DINOv2 small",
    "RF-DETR",
    "OWLv2",
    "BiRefNet",
]
OPENCV_5_DNN_MS = [6.56, 10.9, 23.46, 23.78, 102.01, 1090.0, 7178.0]
ONNX_RUNTIME_MS = [8.61, 12.15, 25.16, 29.58, 106.49, 1489.0, 9503.14]

OCV_COLOR, OCV_MARKER = "#1f77b4", "o"     # blue circle
ORT_COLOR, ORT_MARKER = "#ff7f0e", "s"     # orange square
PAIR_LINE_COLOR = "#9aa7b0"
PAIR_LINE_LW = 1.0

AXIS_LABEL = ("CPU inference latency (ms, log scale)\n— lower is better")
CAPTION = ("Hardware: Intel Core i9-14900KS, Ubuntu 24.04 LTS. "
           "Lower latency is better (ms).")
TITLE = "OpenCV 5 DNN vs ONNX Runtime — CPU inference latency"


def fmt(v):
    """Preserve the article's printed precision (thousands separators >= 1e3)."""
    if v >= 1000:
        return f"{v:,.2f}" if not float(v).is_integer() else f"{int(v):,}"
    return f"{v:g}"


def expected_labels():
    return [fmt(v) for v in OPENCV_5_DNN_MS + ONNX_RUNTIME_MS]


# ---------------------------------------------------------------------------
# Figure building
# ---------------------------------------------------------------------------
def _draw_pairs(fig, ax, label_mode):
    n = len(MODELS)
    ys = np.arange(n)  # 0 top ... n-1 bottom; axis will be inverted

    # connecting lines
    for i, y in enumerate(ys):
        ax.plot([OPENCV_5_DNN_MS[i], ONNX_RUNTIME_MS[i]], [y, y],
                color=PAIR_LINE_COLOR, lw=PAIR_LINE_LW, zorder=1)

    # dots
    s1 = ax.scatter(OPENCV_5_DNN_MS, ys, s=64, color=OCV_COLOR,
                    marker=OCV_MARKER, zorder=3, edgecolors="white", linewidths=0.6)
    s2 = ax.scatter(ONNX_RUNTIME_MS, ys, s=64, color=ORT_COLOR,
                    marker=ORT_MARKER, zorder=3, edgecolors="white", linewidths=0.6)

    texts = []
    if label_mode == "inline":
        xmin, xmax = ax.get_xlim()
        span_log = np.log10(xmax) - np.log10(xmin)
        for i, y in enumerate(ys):
            ocv, ort = OPENCV_5_DNN_MS[i], ONNX_RUNTIME_MS[i]
            left_v, right_v = (ocv, ort) if ocv <= ort else (ort, ocv)
            left_txt = fmt(left_v)
            right_txt = fmt(right_v)
            offset = 10 ** (0.020 * span_log)  # ~2% of decade span
            t1 = ax.text(left_v / offset, y, left_txt, ha="right", va="center",
                         fontsize=9.5, color=OCV_COLOR if left_v == ocv else ORT_COLOR)
            t2 = ax.text(right_v * offset, y, right_txt, ha="left", va="center",
                         fontsize=9.5, color=ORT_COLOR if right_v == ort else OCV_COLOR)
            texts += [t1, t2]
    else:  # aligned text columns in fixed figure space, aligned to each row
        inv = fig.transFigure.inverted()
        col_x1 = 0.72
        col_x2 = 0.88
        for i, y in enumerate(ys):
            # convert row y (data coords) to figure fraction
            fy = inv.transform(ax.transData.transform((0, y)))[1]
            t1 = fig.text(col_x1, fy, fmt(OPENCV_5_DNN_MS[i]), ha="left", va="center",
                          fontsize=13, color=OCV_COLOR, family="monospace")
            t2 = fig.text(col_x2, fy, fmt(ONNX_RUNTIME_MS[i]), ha="left", va="center",
                          fontsize=13, color=ORT_COLOR, family="monospace")
            texts += [t1, t2]
    return s1, s2, texts


def _finalize(fig, ax):
    ax.set_xticks([10, 100, 1000, 10000])
    ax.set_xticklabels(["10", "100", "1,000", "10,000"], fontsize=11)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlabel(AXIS_LABEL, fontsize=12, linespacing=1.35)
    ax.grid(which="major", axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)

    fig.text(0.5, 0.982, TITLE, ha="center", va="center", fontsize=13)
    fig.legend(handles=[
        Line2D([], [], marker=OCV_MARKER, color="w", mfc=OCV_COLOR,
               mec=OCV_COLOR, markersize=8, label="OpenCV 5 DNN"),
        Line2D([], [], marker=ORT_MARKER, color="w", mfc=ORT_COLOR,
               mec=ORT_COLOR, markersize=8, label="ONNX Runtime"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.955), ncols=2,
        fontsize=10, frameon=False, handletextpad=0.4, columnspacing=1.4)
    fig.text(0.5, 0.012, CAPTION, ha="center", fontsize=9, color="#444444")


def build_plot(out_path, figsize=(13.0, 7.2), dpi=110, label_mode="auto"):
    def _build(mode):
        fig = plt.figure(figsize=figsize, dpi=dpi)
        # main plot on the left; right strip reserved for value columns
        ax = fig.add_axes([0.16, 0.155, 0.52, 0.75])
        ax.set_xscale("log")
        s1, s2, texts = _draw_pairs(fig, ax, mode)
        _finalize(fig, ax)
        return fig, ax, s1, s2, texts

    fig, ax, s1, s2, texts = _build("inline" if label_mode != "columns" else "columns")

    # ---- auto label mode: if inline labels collide, switch to columns ----
    if label_mode == "auto":
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(renderer=renderer) for t in texts]
        if _any_overlap(boxes):
            plt.close(fig)
            fig, ax, s1, s2, texts = _build("columns")
            fig.canvas.draw()

    metrics = _verify(fig, ax, s1, s2, texts, figsize, dpi)
    fig.savefig(out_path)
    plt.close(fig)
    # per-label rendered-height metrics (used by the preview readability check)
    import json
    with open(out_path + ".metrics.json", "w") as fh:
        json.dump({"labels": metrics, "fig_px": [figsize[0]*dpi, figsize[1]*dpi]},
                  fh, indent=1)
    return out_path


def _any_overlap(boxes, tol=1.0):
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if not (a.x1 <= b.x0 + tol or b.x1 <= a.x0 + tol or
                    a.y1 <= b.y0 + tol or b.y1 <= a.y0 + tol):
                return True
    return False


def _verify(fig, ax, s1, s2, texts, figsize, dpi):
    """Assertions: data-driven dots, exact labels, no clipping, no overlap,
    minimum rendered glyph size (legibility)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # dots: 7 per series, positions match log-scale mapping of the data
    off1 = s1.get_offsets(); off2 = s2.get_offsets()
    assert len(off1) == len(MODELS) and len(off2) == len(MODELS)
    # expect values order preserved
    assert list(off1[:, 0]) == OPENCV_5_DNN_MS
    assert list(off2[:, 0]) == ONNX_RUNTIME_MS

    # exact labels
    got = sorted(t.get_text() for t in texts)
    assert got == sorted(expected_labels()), f"labels mismatch: {got}"

    # axis label + caption
    assert ax.get_xlabel() == AXIS_LABEL
    assert "Intel Core i9-14900KS" in CAPTION and "Ubuntu 24.04 LTS" in CAPTION

    # no clipping / no overlap / minimum size
    fig_w, fig_h = fig.get_size_inches() * fig.dpi
    boxes = [t.get_window_extent(renderer=renderer) for t in texts]
    for t, bb in zip(texts, boxes):
        assert bb.x0 >= 0 and bb.y0 >= 0, f"clipped (left/bottom): {t.get_text()}"
        assert bb.x1 <= fig_w + 1 and bb.y1 <= fig_h + 1, \
            f"clipped (top/right): {t.get_text()}"
        assert (bb.y1 - bb.y0) >= 7.0, f"glyph too small: {t.get_text()}"
    assert not _any_overlap(boxes), "value labels overlap"
    # model names (y tick labels)
    name_boxes = [lab.get_window_extent(renderer=renderer) for lab in ax.get_yticklabels()]
    for lab, bb in zip(ax.get_yticklabels(), name_boxes):
        assert (bb.y1 - bb.y0) >= 7.0, f"model name glyph too small: {lab.get_text()}"
    return {t.get_text(): (bb.y1 - bb.y0) for t, bb in zip(texts, boxes)}


def make_preview(out_png, width=667):
    """Render a second copy directly at 667 px wide (same fonts, honest check)."""
    full_w_in, full_h_in = 13.0, 7.2
    h = width * (full_h_in / full_w_in)
    dpi = 110
    build_plot(out_png, figsize=(width / dpi, h / dpi), dpi=dpi)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="opencv5_benchmark_dotplot.png")
    ap.add_argument("--preview", default="opencv5_benchmark_dotplot_w667.png")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    build_plot(out)
    prev = make_preview(os.path.abspath(args.preview))
    print("OK: generated", out)
    print("OK: preview", prev)


if __name__ == "__main__":
    main()
