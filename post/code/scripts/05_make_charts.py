"""Generate matplotlib PNGs for the post — full 10-pipeline matrix.

Pipelines (in canonical order):
  pi_small  PageIndex 5.4-mini
  pi_large  PageIndex 5.4
  bl_small  Baseline naive · 5.4-mini + emb-small
  bl_bn_ml  Baseline naive · 5.4-mini + emb-large
  bl_bn_fs  Baseline naive · 5.4 + emb-small
  bl_large  Baseline naive · 5.4 + emb-large
  bl_bt_ms  Baseline tuned · 5.4-mini + emb-small
  bl_tuned  Baseline tuned · 5.4-mini + emb-large
  bl_bt_fs  Baseline tuned · 5.4 + emb-small
  bl_bt_fl  Baseline tuned · 5.4 + emb-large
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
IMG = ROOT / "post" / "images"
IMG.mkdir(parents=True, exist_ok=True)

PIPELINES = [
    "pi_small", "pi_large",
    "bl_small", "bl_bn_ml", "bl_bn_fs", "bl_large",
    "bl_bt_ms", "bl_tuned", "bl_bt_fs", "bl_bt_fl",
]
LABELS = {
    "pi_small":  "PageIndex 5.4-mini",
    "pi_large":  "PageIndex 5.4",
    "bl_small":  "Naive · 5.4-mini + emb-small",
    "bl_bn_ml":  "Naive · 5.4-mini + emb-large",
    "bl_bn_fs":  "Naive · 5.4 + emb-small",
    "bl_large":  "Naive · 5.4 + emb-large",
    "bl_bt_ms":  "Tuned · 5.4-mini + emb-small",
    "bl_tuned":  "Tuned · 5.4-mini + emb-large",
    "bl_bt_fs":  "Tuned · 5.4 + emb-small",
    "bl_bt_fl":  "Tuned · 5.4 + emb-large",
}
# Two PageIndex (blues), four naive baselines (oranges), four tuned baselines (greens).
COLORS = {
    "pi_small":  "#93c5fd",  # blue-300
    "pi_large":  "#1d4ed8",  # blue-700
    "bl_small":  "#fed7aa",  # orange-200
    "bl_bn_ml":  "#fdba74",  # orange-300
    "bl_bn_fs":  "#fb923c",  # orange-400
    "bl_large":  "#c2410c",  # orange-700
    "bl_bt_ms":  "#a7f3d0",  # emerald-200
    "bl_tuned":  "#6ee7b7",  # emerald-300
    "bl_bt_fs":  "#10b981",  # emerald-500
    "bl_bt_fl":  "#065f46",  # emerald-800
}

DOCS_ORDER = ["apple", "berkshire", "amd", "boeing"]
DOC_LABELS = {"apple": "Apple", "berkshire": "Berkshire",
              "amd": "AMD", "boeing": "Boeing"}

PAGE_BG = "#fafbfc"
TEXT_PRIMARY = "#111827"
TEXT_MUTED = "#6b7280"
GRID = "#e5e7eb"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"],
    "font.size": 11,
    "axes.facecolor": PAGE_BG,
    "figure.facecolor": PAGE_BG,
    "savefig.facecolor": PAGE_BG,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_MUTED,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlepad": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 180,
})


def pipeline_key(r):
    short = "pi" if r["pipeline"] == "pageindex" else "bl"
    return f"{short}_{r.get('config', 'small')}"


def load_runs():
    runs = []
    for p in sorted(RESULTS.glob("runs_*_scored.jsonl")):
        runs.extend(json.loads(l) for l in p.open())
    return runs


# ─── Heatmap: pipeline × doc ─────────────────────────────────────────────────

def chart_heatmap(runs, out):
    rows = defaultdict(lambda: defaultdict(list))
    for r in runs:
        rows[pipeline_key(r)][r["doc"]].append(r)

    matrix = np.full((len(PIPELINES), len(DOCS_ORDER)), np.nan)
    text = np.full((len(PIPELINES), len(DOCS_ORDER)), "", dtype=object)
    for i, k in enumerate(PIPELINES):
        for j, d in enumerate(DOCS_ORDER):
            cell = rows[k][d]
            if not cell:
                text[i, j] = "—"
                continue
            n = len(cell)
            correct = sum(r["judge"]["correct"] for r in cell)
            matrix[i, j] = 100 * correct / n
            text[i, j] = f"{correct}/{n}\n{matrix[i, j]:.0f}%"

    cmap = LinearSegmentedColormap.from_list(
        "acc",
        [(0.0, "#fee2e2"), (0.5, "#fef3c7"), (0.85, "#d1fae5"), (1.0, "#10b981")],
    )

    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(len(PIPELINES)):
        for j in range(len(DOCS_ORDER)):
            txt = text[i, j]
            if txt == "—":
                ax.text(j, i, "build\nfailed", ha="center", va="center",
                        fontsize=9, color="#991b1b", fontweight=700, fontstyle="italic")
            else:
                color = "#111827" if (np.isnan(matrix[i, j]) or matrix[i, j] < 70) else "#064e3b"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=10, color=color, fontweight=600)
    ax.set_xticks(range(len(DOCS_ORDER)))
    ax.set_xticklabels([DOC_LABELS[d] for d in DOCS_ORDER],
                       fontsize=11, color=TEXT_PRIMARY, fontweight=600)
    ax.set_yticks(range(len(PIPELINES)))
    ax.set_yticklabels([LABELS[k] for k in PIPELINES],
                       fontsize=10, color=TEXT_PRIMARY)
    ax.tick_params(axis="x", length=0, pad=8, top=True, labeltop=True,
                   bottom=False, labelbottom=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Accuracy per pipeline × document   (correct / n)", loc="left",
                 x=-0.02, pad=22)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_ticks([0, 50, 100])
    cbar.set_ticklabels(["0%", "50%", "100%"])
    cbar.ax.tick_params(length=0, colors=TEXT_MUTED, labelsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


# ─── Per-doc grouped bars: 10 pipelines × 4 docs ──────────────────────────────

def chart_accuracy_per_doc(runs, out):
    rows = defaultdict(lambda: defaultdict(list))
    for r in runs:
        rows[pipeline_key(r)][r["doc"]].append(r)

    x = np.arange(len(DOCS_ORDER))
    n_pipes = len(PIPELINES)
    total_w = 0.84
    w = total_w / n_pipes
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    for i, k in enumerate(PIPELINES):
        accs = []
        for d in DOCS_ORDER:
            cell = rows[k][d]
            accs.append(100 * sum(r["judge"]["correct"] for r in cell) /
                        max(1, len(cell)) if cell else None)
        offset = (i - (n_pipes - 1) / 2) * w
        for j, a in enumerate(accs):
            xpos = x[j] + offset
            if a is None:
                ax.text(xpos, 5, "✕", ha="center", va="bottom",
                        fontsize=10, color="#991b1b", fontweight=700)
                continue
            ax.bar(xpos, a, w * 0.9, color=COLORS[k], edgecolor="none",
                   label=LABELS[k] if j == 0 else None)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25))
    ax.set_yticklabels([f"{p}%" for p in range(0, 101, 25)])
    ax.set_xticks(x)
    ax.set_xticklabels([DOC_LABELS[d] for d in DOCS_ORDER],
                       fontsize=11, color=TEXT_PRIMARY, fontweight=600)
    ax.set_title("Accuracy per document  ·  10 pipelines side-by-side",
                 loc="left", x=-0.02)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=5,
              frameon=False, fontsize=8.5)
    fig.subplots_adjust(bottom=0.30)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


# ─── Pareto: cost vs accuracy ────────────────────────────────────────────────

def chart_pareto(runs, out):
    by = defaultdict(list)
    for r in runs:
        by[pipeline_key(r)].append(r)
    pts = []
    for k in PIPELINES:
        rows = by[k]
        if not rows:
            continue
        n = len(rows)
        acc = 100 * sum(r["judge"]["correct"] for r in rows) / n
        cost = sum(r["usage"]["cost_usd"] for r in rows)
        pts.append((k, acc, cost, n))

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for k, acc, cost, n in pts:
        ax.scatter(cost, acc, s=160, color=COLORS[k], edgecolors="white",
                   linewidth=2, zorder=3)
        # Label placement: nudge to avoid overlap
        ax.annotate(LABELS[k], (cost, acc),
                    xytext=(8, 6), textcoords="offset points",
                    fontsize=9, color=TEXT_PRIMARY, fontweight=600)

    ax.set_xscale("log")
    ax.set_xlabel("Total eval cost across all 4 documents (USD, log scale)")
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_title("Cost vs accuracy  ·  the Pareto frontier",
                 loc="left", x=-0.02)
    ax.set_ylim(70, 100)
    ax.grid(True, axis="both", color=GRID, linewidth=0.8)
    ax.tick_params(axis="both", length=0)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


# ─── Latency boxplot ─────────────────────────────────────────────────────────

def chart_latency(runs, out):
    by = defaultdict(list)
    for r in runs:
        by[pipeline_key(r)].append(r["latency_ms"])
    pipelines = [k for k in PIPELINES if by[k]]
    data = [by[k] for k in pipelines]
    fig, ax = plt.subplots(figsize=(11, 7))
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6,
                    medianprops={"color": "white", "linewidth": 2.5},
                    whiskerprops={"color": TEXT_MUTED, "linewidth": 1.2},
                    capprops={"color": TEXT_MUTED, "linewidth": 1.2},
                    flierprops={"marker": "o", "markersize": 3,
                                "markerfacecolor": TEXT_MUTED,
                                "markeredgecolor": "none"})
    for patch, k in zip(bp["boxes"], pipelines):
        patch.set_facecolor(COLORS[k])
        patch.set_edgecolor("none")
    ax.set_yticklabels([LABELS[k] for k in pipelines], color=TEXT_PRIMARY)
    ax.set_xlabel("Latency per question (ms)")
    ax.set_title("Per-query latency distribution", loc="left", x=-0.02)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    for i, k in enumerate(pipelines, start=1):
        ax.text(np.median(by[k]), i + 0.42, f"med {int(np.median(by[k]))} ms",
                ha="center", fontsize=8.5, color=TEXT_MUTED)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


# ─── Cost per doc ────────────────────────────────────────────────────────────

def chart_cost(runs, out):
    by = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by[pipeline_key(r)][r["doc"]].append(r["usage"]["cost_usd"])
    docs = DOCS_ORDER
    pipelines = [k for k in PIPELINES if by[k]]
    x = np.arange(len(docs))
    n_pipes = len(pipelines)
    total_w = 0.84
    w = total_w / n_pipes
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    for i, k in enumerate(pipelines):
        vals = [sum(by[k][d]) for d in docs]
        offset = (i - (n_pipes - 1) / 2) * w
        ax.bar(x + offset, vals, w * 0.9, label=LABELS[k], color=COLORS[k],
               edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels([DOC_LABELS[d] for d in docs],
                       fontsize=11, color=TEXT_PRIMARY, fontweight=600)
    ax.set_ylabel("Total query cost (USD)")
    ax.set_yscale("log")
    ax.set_title("Eval-time cost per document (log scale)  ·  excludes one-time index build",
                 loc="left", x=-0.02)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5,
              frameon=False, fontsize=8.5)
    fig.subplots_adjust(bottom=0.27)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


def main():
    runs = load_runs()
    if not runs:
        sys.exit("no scored runs found — run 03_score.py first")
    print(f"loaded {len(runs)} runs")
    chart_heatmap(runs, IMG / "chart_heatmap.png")
    chart_accuracy_per_doc(runs, IMG / "chart_accuracy_per_doc.png")
    chart_pareto(runs, IMG / "chart_pareto.png")
    chart_latency(runs, IMG / "chart_latency.png")
    chart_cost(runs, IMG / "chart_cost.png")
    print(f"\nwrote 5 charts to {IMG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
