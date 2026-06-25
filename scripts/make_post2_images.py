"""Generate hero cards and explanatory diagrams for the two follow-on posts.

Outputs:
  rag-vs-finetuning/images/hero_rag_vs_ft.png
  how-to-finetune/images/hero_how_to_finetune.png
  how-to-finetune/images/what_to_finetune.png
  how-to-finetune/images/finetune_workflow.png
  how-to-finetune/images/cost_shape.png

Palette and typography match scripts/05_make_charts.py so the series looks
consistent. No emoji, no unicode arrows in label text; flow is shown with real
drawn edges only.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

CRASHER = Path(__file__).resolve().parent.parent.parent
OUT1 = CRASHER / "rag-vs-finetuning" / "images"
OUT2 = CRASHER / "how-to-finetune" / "images"
OUT1.mkdir(parents=True, exist_ok=True)
OUT2.mkdir(parents=True, exist_ok=True)

# Palette (shared with the bake-off charts)
PAGE_BG = "#fafbfc"
INK = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"
RAG = "#10b981"        # emerald: retrieval, the cheap winner
RAG_DK = "#065f46"
FT = "#2563eb"         # blue: fine-tuning
FT_DK = "#1e3a8a"
BOTH = "#d97706"       # amber: the hybrid
RED = "#b91c1c"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "figure.facecolor": PAGE_BG,
    "savefig.facecolor": PAGE_BG,
    "axes.facecolor": PAGE_BG,
    "figure.dpi": 200,
})


def rbox(ax, x, y, w, h, fc, ec="none", lw=0, r=0.04, alpha=1.0, z=2):
    b = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, alpha=alpha, zorder=z)
    ax.add_patch(b)
    return b


def edge(ax, p0, p1, color=MUTED, lw=2.2, z=3, style="-|>", mut=14):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=mut,
                        linewidth=lw, color=color, zorder=z,
                        shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def blank_ax(fig, rect=(0, 0, 1, 1)):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return ax


# 1. Hero card for article 1: RAG or Fine-tuning?
def hero_rag_vs_ft(out):
    fig = plt.figure(figsize=(12, 6.3))
    ax = blank_ax(fig)
    rbox(ax, 0, 0, 100, 100, PAGE_BG)
    # left/right tint panels
    rbox(ax, 6, 14, 40, 58, "#ecfdf5", r=2.2)
    rbox(ax, 54, 14, 40, 58, "#eff6ff", r=2.2)
    # panel headers
    ax.text(26, 64, "RAG", ha="center", va="center", color=RAG_DK,
            fontsize=30, fontweight="bold")
    ax.text(26, 55, "changes the prompt", ha="center", va="center",
            color=RAG_DK, fontsize=13)
    ax.text(26, 44, "knowledge lives outside\nthe model, pulled in fresh\nat query time",
            ha="center", va="center", color="#047857", fontsize=11.5, linespacing=1.5)
    ax.text(26, 26, "measured here:\n93% correct, $0.003 per question",
            ha="center", va="center", color=RAG_DK, fontsize=11,
            fontweight="bold", linespacing=1.6)

    ax.text(74, 64, "Fine-tuning", ha="center", va="center", color=FT_DK,
            fontsize=30, fontweight="bold")
    ax.text(74, 55, "changes the weights", ha="center", va="center",
            color=FT_DK, fontsize=13)
    ax.text(74, 44, "behaviour, format and tone\nbaked into the parameters\nby training",
            ha="center", va="center", color="#1d4ed8", fontsize=11.5, linespacing=1.5)
    ax.text(74, 26, "from the literature, not\nfrom this benchmark",
            ha="center", va="center", color=FT_DK, fontsize=11,
            fontstyle="italic", linespacing=1.6)

    # centre "or"
    rbox(ax, 45.5, 38, 9, 12, "#111827", r=4.5, z=4)
    ax.text(50, 44, "or?", ha="center", va="center", color="white",
            fontsize=17, fontweight="bold", zorder=5)

    # title strip
    ax.text(6, 90, "RAG or Fine-tuning?", ha="left", va="center", color=INK,
            fontsize=26, fontweight="bold")
    ax.text(6, 81, "Hard numbers for one half of the question, and the rule I use instead of picking a side.",
            ha="left", va="center", color=MUTED, fontsize=12.5)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", out)


# 2. Hero card for article 2: How to fine-tune (continuation)
def hero_how_to_finetune(out):
    fig = plt.figure(figsize=(12, 6.3))
    ax = blank_ax(fig)
    rbox(ax, 0, 0, 100, 100, PAGE_BG)
    # series tag
    rbox(ax, 6, 84, 30, 8, "#eff6ff", r=2.6)
    ax.text(8.5, 88, "PART TWO OF TWO", ha="left", va="center", color=FT_DK,
            fontsize=11, fontweight="bold")
    ax.text(6, 72, "How to fine-tune", ha="left", va="center", color=INK,
            fontsize=33, fontweight="bold")
    ax.text(6, 62, "once you have decided RAG is not enough",
            ha="left", va="center", color=MUTED, fontsize=15)

    # five chips representing the workflow, drawn as a clean track
    steps = ["Scope the\ngap", "Curate the\ndataset", "Pick LoRA,\nnot full",
             "Train &\nevaluate", "Beat the\nRAG baseline"]
    cols = [FT, FT, FT, FT, RAG]
    x0, w, gap, y, h = 6.5, 15.6, 2.7, 20, 22
    for i, (s, c) in enumerate(zip(steps, cols)):
        x = x0 + i * (w + gap)
        rbox(ax, x, y, w, h, "white", ec=c, lw=2.2, r=1.8)
        rbox(ax, x, y + h - 6, w, 6, c, r=1.8)
        ax.text(x + w / 2, y + h - 3, f"STEP {i+1}", ha="center", va="center",
                color="white", fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, y + (h - 6) / 2, s, ha="center", va="center",
                color=INK, fontsize=11.5, fontweight="bold", linespacing=1.4)
        if i < len(steps) - 1:
            edge(ax, (x + w + 0.3, y + (h - 6) / 2), (x + w + gap - 0.3, y + (h - 6) / 2),
                 color=MUTED, lw=2, mut=12)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", out)


# 3. What to fine-tune vs what to leave in RAG (grounded in the bake-off stats)
def what_to_finetune(out):
    fig = plt.figure(figsize=(12, 7))
    ax = blank_ax(fig)
    ax.text(50, 95, "Where the line goes", ha="center", va="center",
            color=INK, fontsize=21, fontweight="bold")
    ax.text(50, 88.5,
            "The bake-off settles the knowledge half. Do not spend a training run on what RAG already does.",
            ha="center", va="center", color=MUTED, fontsize=12)

    # Left column: leave in RAG
    rbox(ax, 5, 12, 43, 68, "#ecfdf5", r=1.6)
    rbox(ax, 5, 72, 43, 8, RAG, r=1.6)
    ax.text(26.5, 76, "LEAVE IN RAG", ha="center", va="center",
            color="white", fontsize=13, fontweight="bold")
    rag_items = [
        ("Recalling facts from your docs", "tuned RAG hit 93% correct"),
        ("Keeping answers current", "edit a document, no retrain"),
        ("Citing the source passage", "auditable by construction"),
        ("Cost per answer", "about $0.003 per question"),
        ("Not inventing specifics", "98% faithful on the tuned run"),
    ]
    for i, (a, b) in enumerate(rag_items):
        yy = 66 - i * 10.6
        ax.text(9, yy, a, ha="left", va="center", color=INK, fontsize=12.2,
                fontweight="bold")
        ax.text(9, yy - 3.6, b, ha="left", va="center", color=RAG_DK, fontsize=10.5)

    # Right column: fine-tune for
    rbox(ax, 52, 12, 43, 68, "#eff6ff", r=1.6)
    rbox(ax, 52, 72, 43, 8, FT, r=1.6)
    ax.text(73.5, 76, "FINE-TUNE FOR", ha="center", va="center",
            color="white", fontsize=13, fontweight="bold")
    ft_items = [
        ("A rigid output format", "strict JSON, a fixed schema"),
        ("A house tone or style", "consistent voice the prompt can't pin"),
        ("A domain task shape", "classify into your own taxonomy"),
        ("Awkward input formats", "the base model fumbles them"),
        ("Inference cost at huge volume", "stable data, amortise the run"),
    ]
    for i, (a, b) in enumerate(ft_items):
        yy = 66 - i * 10.6
        ax.text(56, yy, a, ha="left", va="center", color=INK, fontsize=12.2,
                fontweight="bold")
        ax.text(56, yy - 3.6, b, ha="left", va="center", color=FT_DK, fontsize=10.5)

    # divider note
    ax.text(50, 6.5, "Need both behaviour and current facts? Fine-tune a small adapter and still retrieve at query time.",
            ha="center", va="center", color=BOTH, fontsize=11, fontweight="bold")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", out)


# 4. The fine-tuning workflow as a vertical-step diagram with the RAG gate up front
def finetune_workflow(out):
    fig = plt.figure(figsize=(11.5, 8.2))
    ax = blank_ax(fig)
    ax.text(50, 96, "A fine-tuning workflow that starts by trying not to",
            ha="center", va="center", color=INK, fontsize=18, fontweight="bold")

    # Gate box at top
    rbox(ax, 28, 84, 44, 9, "#ecfdf5", ec=RAG, lw=2.2, r=1.4)
    ax.text(50, 88.5, "Can a tuned RAG baseline already do this?",
            ha="center", va="center", color=RAG_DK, fontsize=12.5, fontweight="bold")
    # yes branch off to the side
    rbox(ax, 79, 84.5, 17, 8, "white", ec=RAG, lw=1.8, r=1.4)
    ax.text(87.5, 88.5, "Yes: ship RAG,\nstop here", ha="center", va="center",
            color=RAG_DK, fontsize=10.5, fontweight="bold", linespacing=1.4)
    edge(ax, (72, 88.5), (79, 88.5), color=RAG, lw=2)

    steps = [
        ("1  Scope the behavioural gap",
         "Name exactly what RAG cannot do: format, tone, task shape. If it is a fact, go back to RAG."),
        ("2  Curate the dataset",
         "A few hundred to a few thousand clean input-output pairs in the exact target format. Quality dominates everything."),
        ("3  Choose a method",
         "Start with LoRA or QLoRA: train small adapter weights, not the whole model. Cheaper, reversible, easy to A/B."),
        ("4  Train, then hold out",
         "Keep a test split the model never sees. Watch for overfitting to phrasing rather than learning the behaviour."),
        ("5  Evaluate against the RAG baseline",
         "Same questions, same judge. The bar is not 'is it good', it is 'does it beat RAG plus prompting on the gap'."),
        ("6  Deploy, and keep retrieval",
         "Adapter for behaviour, retrieval for fresh facts. Re-run the eval whenever the base model or data moves."),
    ]
    top, h, gap = 78, 9.2, 2.0
    cx = 50
    bw = 80
    for i, (title, body) in enumerate(steps):
        y = top - i * (h + gap)
        c = RAG if i == len(steps) - 1 else FT
        rbox(ax, cx - bw / 2, y - h, bw, h, "white", ec=c, lw=2.0, r=1.0)
        rbox(ax, cx - bw / 2, y - h, 1.6, h, c, r=0)
        ax.text(cx - bw / 2 + 3.5, y - 2.6, title, ha="left", va="center",
                color=INK, fontsize=12.5, fontweight="bold")
        ax.text(cx - bw / 2 + 3.5, y - 6.4, body, ha="left", va="center",
                color=MUTED, fontsize=10.3)
        if i < len(steps) - 1:
            edge(ax, (cx, y - h - 0.2), (cx, y - h - gap + 0.2), color=MUTED, lw=2, mut=12)
    edge(ax, (50, 84), (50, 78.2), color=MUTED, lw=2, mut=12)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", out)


# 5. Cost shape: qualitative. RAG accrues per query from zero; fine-tuning starts
#    with a training cost then accrues more slowly. Axes are deliberately
#    unit-less so no precise (and unmeasured) break-even can be read off.
def cost_shape(out):
    fig, ax = plt.subplots(figsize=(11, 6))
    q = np.linspace(0, 100, 400)
    rag = 3.0 * q                            # steeper per-query slope, from origin
    ft_train = 120.0                         # starts with a training cost
    ft = ft_train + 0.8 * q                  # then accrues more slowly
    cross = ft_train / (3.0 - 0.8)

    ax.plot(q, rag, color=RAG, linewidth=3,
            label="RAG: no training cost, steeper per-query slope (the real slope is ~$0.003/query)")
    ax.plot(q, ft, color=FT, linewidth=3,
            label="Fine-tune: a training cost up front, then cheaper per query (shape only, not measured)")

    ax.axvline(cross, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("the lines only cross if the\ndata stays still long enough to get there",
                (cross, 3.0 * cross), xytext=(cross + 5, 70),
                fontsize=10.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))

    ax.set_xlabel("Query volume over the data's lifetime  (low to high)",
                  color=MUTED, fontsize=11)
    ax.set_ylabel("Cumulative cost  (relative)", color=MUTED, fontsize=11)
    ax.set_title("Where the cost lives: per-query versus front-loaded",
                 loc="left", color=INK, fontsize=15, fontweight="bold", pad=14)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 320)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.text(0.5, -0.02,
             "Schematic. Only the RAG per-query cost ($0.003/question) is measured; the fine-tuning curve shows shape, not magnitude.",
             ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    hero_rag_vs_ft(OUT1 / "hero_rag_vs_ft.png")
    hero_how_to_finetune(OUT2 / "hero_how_to_finetune.png")
    what_to_finetune(OUT2 / "what_to_finetune.png")
    finetune_workflow(OUT2 / "finetune_workflow.png")
    cost_shape(OUT2 / "cost_shape.png")
    print("done")
