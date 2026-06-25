"""Generate draw.io XML diagrams + render polished PNGs.

The .drawio sources can be opened at app.diagrams.net for editing.
PNGs are rendered with matplotlib (drawio CLI is broken in headless macOS),
styled to read cleanly: white cards, top accent stripe (no left stripe — that
clashed with right-pointing arrowheads), strong gray arrows, generous spacing.
"""
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
DRAWIO_DIR = ROOT / "post" / "drawio_src"
IMG = ROOT / "post" / "images"
DRAWIO_DIR.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)

ACCENT = {
    "doc":    "#3b82f6",   # blue-500
    "llm":    "#f59e0b",   # amber-500
    "data":   "#10b981",   # emerald-500
    "query":  "#ef4444",   # red-500
    "answer": "#8b5cf6",   # violet-500
}
CARD_FILL    = "#ffffff"
CARD_BORDER  = "#e5e7eb"   # gray-200
TEXT_PRIMARY = "#111827"   # gray-900
TEXT_MUTED   = "#6b7280"   # gray-500
PAGE_BG      = "#fafbfc"
ARROW_COLOR  = "#374151"   # gray-700 — strong, readable
ARROW_DASHED = "#9ca3af"

DRAWIO_STYLES = {
    "doc":    "rounded=1;whiteSpace=wrap;html=1;fillColor=#dbeafe;strokeColor=#3b82f6;fontSize=13;fontStyle=1;shadow=1;",
    "llm":    "rounded=1;whiteSpace=wrap;html=1;fillColor=#fef3c7;strokeColor=#f59e0b;fontSize=13;shadow=1;",
    "data":   "rounded=1;whiteSpace=wrap;html=1;fillColor=#d1fae5;strokeColor=#10b981;fontSize=13;shadow=1;",
    "query":  "rounded=1;whiteSpace=wrap;html=1;fillColor=#fee2e2;strokeColor=#ef4444;fontSize=13;fontStyle=1;shadow=1;",
    "answer": "rounded=1;whiteSpace=wrap;html=1;fillColor=#ede9fe;strokeColor=#8b5cf6;fontSize=13;fontStyle=1;shadow=1;",
    "title":  "text;html=1;align=center;verticalAlign=middle;fontSize=20;fontStyle=1;",
}
EDGE = "endArrow=classic;html=1;rounded=1;strokeWidth=2;strokeColor=#374151;fontSize=11;fontColor=#374151;"
EDGE_DASHED = "endArrow=classic;html=1;rounded=1;strokeWidth=2;strokeColor=#9ca3af;dashed=1;fontSize=11;fontColor=#6b7280;"


def emit_drawio(boxes, edges, page_w, page_h):
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for bid, label, x, y, w, h, kind in boxes:
        cells.append(
            f'<mxCell id="{bid}" value="{escape(label)}" style="{DRAWIO_STYLES[kind]}" '
            f'vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )
    for e in edges:
        src, dst, *rest = e
        label = rest[0] if len(rest) > 0 else ""
        dashed = rest[1] if len(rest) > 1 else False
        style = EDGE_DASHED if dashed else EDGE
        cells.append(
            f'<mxCell id="e_{src}_{dst}" value="{escape(label)}" '
            f'style="{style}" edge="1" parent="1" source="{src}" target="{dst}">'
            f'<mxGeometry relative="1" as="geometry"/></mxCell>'
        )
    return f'''<mxfile host="app.diagrams.net">
  <diagram name="Page-1" id="diagram1">
    <mxGraphModel dx="{page_w}" dy="{page_h}" grid="1" gridSize="10" guides="1"
                  tooltips="1" connect="1" arrows="1" fold="1" page="1"
                  pageScale="1" pageWidth="{page_w}" pageHeight="{page_h}"
                  math="0" shadow="1">
      <root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>'''


# ─── MATPLOTLIB RENDERER ─────────────────────────────────────────────────────

FONT_SIZE_LABEL = 11
H_PAD = 32
STRIPE_H = 4   # top accent stripe height (px)


def _attach_point(box, target_pt):
    """Pick the connection point on `box` closest to target_pt (clamped to edge)."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    tx, ty = target_pt
    dx, dy = tx - cx, ty - cy
    if abs(dx) * h >= abs(dy) * w:
        return (x + w if dx > 0 else x), cy
    return cx, (y + h if dy > 0 else y)


def _autofit_widths(boxes, font_size_pt=FONT_SIZE_LABEL, h_pad=H_PAD):
    """Safety net: only grow box width if the manually-specified width is
    clearly too small for the label. We do NOT widen boxes that already fit,
    because the diagrams are laid out with adjacent neighbors and growing
    a box would push it past its right neighbour and break arrow direction.
    """
    # Empirical: 11pt Helvetica bold at 200dpi rendered through matplotlib
    # data-unit coords (page_w → fig width 1/110 in/data) needs ~8.5 data
    # units per character. Stay conservative.
    px_per_char = 8.5
    out = []
    for b in boxes:
        bid, label, x, y, w, h, kind = b
        if kind == "title":
            out.append(b)
            continue
        longest_line = max(label.split("\n"), key=len) if label else ""
        required_w = len(longest_line) * px_per_char + h_pad
        # Only grow if currently too narrow (not for "looks better" reasons)
        new_w = max(w, int(required_w))
        out.append((bid, label, x, y, new_w, h, kind))
    return out


def render_png(boxes, edges, page_w, page_h, out: Path,
               row_bands=None, title: str | None = None):
    boxes = _autofit_widths(boxes)
    page_w = max(page_w,
                 max((b[2] + b[4] for b in boxes if b[6] != "title"), default=page_w) + 40)

    fig, ax = plt.subplots(figsize=(page_w / 110, page_h / 110), dpi=200)
    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    ax.invert_yaxis()
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), page_w, page_h, facecolor=PAGE_BG,
                           edgecolor="none", zorder=-1))

    for band in (row_bands or []):
        bx, by, bw, bh, _legacy_fill, label = band
        ax.add_patch(FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0,rounding_size=14",
            linewidth=0, facecolor="#f3f4f6", zorder=0,
        ))
        if label:
            ax.text(bx + 22, by + 24, label.upper(),
                    fontsize=9.5, color=TEXT_MUTED,
                    fontweight="bold", zorder=0.5)

    if title:
        ax.text(page_w / 2, 30, title, ha="center", va="center",
                fontsize=19, fontweight="bold", color=TEXT_PRIMARY)

    box_by_id = {}
    for b in boxes:
        bid, label, x, y, w, h, kind = b
        if kind == "title":
            ax.text(x + w / 2, y + h / 2, label,
                    ha="center", va="center", fontsize=12.5,
                    fontweight="bold", color=TEXT_MUTED)
            continue
        accent = ACCENT[kind]
        # Soft drop shadow
        ax.add_patch(FancyBboxPatch(
            (x + 1, y + 3), w, h,
            boxstyle="round,pad=0,rounding_size=10",
            linewidth=0, facecolor=(0, 0, 0, 0.06), zorder=1,
        ))
        # White card
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=10",
            linewidth=1.2, edgecolor=CARD_BORDER, facecolor=CARD_FILL, zorder=2,
        ))
        # Top accent stripe — short, centered, doesn't touch the corners (so it
        # doesn't look like an arrowhead)
        stripe_w = min(w * 0.42, 90)
        ax.add_patch(Rectangle(
            (x + (w - stripe_w) / 2, y + 8), stripe_w, STRIPE_H,
            facecolor=accent, edgecolor="none", zorder=3,
        ))
        # Label centered in body (below stripe)
        ax.text(x + w / 2, y + h / 2 + 6,
                label,
                ha="center", va="center",
                fontsize=FONT_SIZE_LABEL, color=TEXT_PRIMARY, zorder=3,
                fontweight=600)
        box_by_id[bid] = (x, y, w, h)

    for e in edges:
        src, dst, *rest = e
        label = rest[0] if len(rest) > 0 else ""
        dashed = rest[1] if len(rest) > 1 else False
        waypoints = rest[2] if len(rest) > 2 else None

        sbox, dbox = box_by_id[src], box_by_id[dst]
        if waypoints:
            first_wp = waypoints[0]
            last_wp = waypoints[-1]
            p_start = _attach_point(sbox, first_wp)
            p_end = _attach_point(dbox, last_wp)
            pts = [p_start] + list(waypoints) + [p_end]
            for i in range(len(pts) - 1):
                is_last = i == len(pts) - 2
                a = pts[i]
                b = pts[i + 1]
                if is_last:
                    arrow = mpatches.FancyArrowPatch(
                        a, b,
                        arrowstyle="-|>,head_length=10,head_width=7",
                        linewidth=2.0,
                        color=ARROW_DASHED if dashed else ARROW_COLOR,
                        linestyle=(0, (5, 4)) if dashed else "-",
                        zorder=4, shrinkA=0, shrinkB=4,
                    )
                else:
                    arrow = mpatches.FancyArrowPatch(
                        a, b,
                        arrowstyle="-",
                        linewidth=2.0,
                        color=ARROW_DASHED if dashed else ARROW_COLOR,
                        linestyle=(0, (5, 4)) if dashed else "-",
                        zorder=4, shrinkA=0, shrinkB=0,
                    )
                ax.add_patch(arrow)
            if label:
                mid_idx = max(range(len(pts) - 1),
                              key=lambda i: (pts[i + 1][0] - pts[i][0]) ** 2 +
                                             (pts[i + 1][1] - pts[i][1]) ** 2)
                a, b = pts[mid_idx], pts[mid_idx + 1]
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                ax.text(mx, my - 12, label, ha="center", va="bottom",
                        fontsize=9.5, color=TEXT_MUTED,
                        bbox=dict(boxstyle="round,pad=0.4",
                                  fc=PAGE_BG, ec="none"),
                        zorder=5)
        else:
            target_pt = (dbox[0] + dbox[2] / 2, dbox[1] + dbox[3] / 2)
            source_pt = (sbox[0] + sbox[2] / 2, sbox[1] + sbox[3] / 2)
            x0, y0 = _attach_point(sbox, target_pt)
            x1, y1 = _attach_point(dbox, source_pt)
            arrow = mpatches.FancyArrowPatch(
                (x0, y0), (x1, y1),
                arrowstyle="-|>,head_length=10,head_width=7",
                linewidth=2.0,
                color=ARROW_DASHED if dashed else ARROW_COLOR,
                linestyle=(0, (5, 4)) if dashed else "-",
                zorder=4, shrinkA=4, shrinkB=4,
            )
            ax.add_patch(arrow)
            if label:
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                ax.text(mx, my - 10, label, ha="center", va="bottom",
                        fontsize=9.5, color=TEXT_MUTED,
                        bbox=dict(boxstyle="round,pad=0.4",
                                  fc=PAGE_BG, ec="none"),
                        zorder=5)

    fig.tight_layout(pad=0.5)
    fig.savefig(out, bbox_inches="tight", dpi=200, facecolor=PAGE_BG)
    plt.close(fig)


# ─── DIAGRAMS ─────────────────────────────────────────────────────────────────

def pageindex_pipeline():
    # Box widths sized for their labels; columns spaced with 40px arrow gaps.
    # BUILD: x=80(220) → 340(200) → 580(220) → 840(260)  ends at 1100
    # QUERY: x=80(180) → 980(240) → 1260(200) → 1500(220) → 1760(200) → 2000(160)
    boxes = [
        # BUILD
        ("pdf",     "10-K PDF\n(121–150 pages)",          80, 110, 220, 80, "doc"),
        ("parse",   "PDF parser\n(PyPDF2)",              340, 110, 200, 80, "data"),
        ("builder", "LLM tree builder",                  580, 110, 220, 80, "llm"),
        ("tree",    "Hierarchical tree\n{title, summary, text}",
                                                          840, 110, 280, 80, "data"),
        # QUERY
        ("q",       "Question",                           80, 380, 180, 80, "query"),
        ("nav",     "LLM navigator\n(picks 1–3 nodes)",  980, 380, 240, 80, "llm"),
        ("nodes",   "Selected\nnode IDs",               1260, 380, 180, 80, "data"),
        ("ctx",     "Concatenated\nsection text",       1480, 380, 240, 80, "data"),
        ("ans",     "LLM answerer",                     1760, 380, 200, 80, "llm"),
        ("a",       "Answer",                           2000, 380, 160, 80, "answer"),
    ]
    edges = [
        ("pdf", "parse"), ("parse", "builder"), ("builder", "tree"),
        ("tree", "nav", "tree (titles + summaries)", True),
        ("q", "nav", "", False, [(260, 420), (980, 420)]),
        ("nav", "nodes"), ("nodes", "ctx"), ("ctx", "ans"), ("ans", "a"),
        ("q", "ans", "question", False, [(170, 540), (1860, 540)]),
    ]
    bands = [
        (40, 70, 2150, 150, None, "Build  (one-time per document)"),
        (40, 340, 2150, 250, None, "Query  (per question)"),
    ]
    return boxes, edges, 2210, 620, bands


def baseline_pipeline():
    # BUILD: x=80(220) → 340(220) → 600(280) → 920(220) → 1180(240)  ends at 1420
    # QUERY: x=80(180) → 300(200)               → 1180(240) → 1460(200) → 1700(200) → 1940(160)
    boxes = [
        ("pdf",    "10-K PDF\n(121–150 pages)",         80, 110, 220, 80, "doc"),
        ("ext",    "pypdf text extract\n(per page)",   340, 110, 220, 80, "data"),
        ("chunk",  "Token chunker\n800 tok / 100 overlap",
                                                        600, 110, 280, 80, "data"),
        ("embed",  "Embedder\n(text-embedding-3)",     920, 110, 220, 80, "llm"),
        ("faiss",  "FAISS index\n(130–175 chunks)",   1180, 110, 240, 80, "data"),
        ("q",      "Question",                          80, 380, 180, 80, "query"),
        ("qe",     "Embed query",                      300, 380, 200, 80, "llm"),
        ("topk",   "Top-5 cosine\nsearch",            1180, 380, 240, 80, "data"),
        ("ctx",    "Top-5 chunks",                    1460, 380, 200, 80, "data"),
        ("ans",    "LLM answerer",                    1700, 380, 200, 80, "llm"),
        ("a",      "Answer",                          1940, 380, 160, 80, "answer"),
    ]
    edges = [
        ("pdf", "ext"), ("ext", "chunk"), ("chunk", "embed"), ("embed", "faiss"),
        ("q", "qe"),
        ("qe", "topk"),
        ("faiss", "topk", "embeddings", True),
        ("topk", "ctx"), ("ctx", "ans"), ("ans", "a"),
        ("q", "ans", "question", False, [(170, 540), (1800, 540)]),
    ]
    bands = [
        (40, 70, 2090, 150, None, "Build  (one-time per document)"),
        (40, 340, 2090, 250, None, "Query  (per question)"),
    ]
    return boxes, edges, 2150, 620, bands


def eval_flow():
    # Three rows (top: PageIndex branch; mid: ground truth; bottom: baseline branch)
    # all converge into LLM judge → metrics on the right.
    # Spacing engineered so arrows go strictly left-to-right (no diagonals through boxes).
    boxes = [
        ("q",   "Eval set\n54 questions  ·  4 docs\n(hand-written + FinanceBench)",
                                                  60, 240, 320, 100, "doc"),
        # Top branch (PageIndex)
        ("p1",  "PageIndex\npipeline",            460, 110, 220, 80, "llm"),
        ("r1",  "Answer + nodes\n+ tokens + latency",  780, 110, 270, 80, "data"),
        # Middle (ground truth)
        ("gt",  "Ground truth\n(hand-extracted)",  460, 260, 270, 80, "doc"),
        # Bottom branch (Baseline)
        ("p2",  "Baseline RAG\npipeline",         460, 410, 220, 80, "llm"),
        ("r2",  "Answer + chunks\n+ tokens + latency", 780, 410, 270, 80, "data"),
        # Convergence
        ("j",   "LLM judge\n(gpt-5.4-mini)\ncorrect? · faithful?",
                                                 1140, 250, 280, 110, "llm"),
        ("m",   "Metrics\naccuracy · latency · cost",
                                                 1500, 270, 280, 80, "answer"),
    ]
    edges = [
        # Eval set fans out to both pipelines (waypoints keep arrows clear of GT box)
        ("q", "p1", "", False, [(400, 290), (400, 150), (440, 150)]),
        ("q", "p2", "", False, [(400, 290), (400, 450), (440, 450)]),
        # Pipelines run their answers
        ("p1", "r1"), ("p2", "r2"),
        # All three feed into the LLM judge
        ("r1", "j", "", False, [(1070, 150), (1120, 150), (1120, 280)]),
        ("gt", "j"),
        ("r2", "j", "", False, [(1070, 450), (1120, 450), (1120, 330)]),
        # Final metrics
        ("j", "m"),
    ]
    return boxes, edges, 1820, 560, None


DIAGRAMS = {
    "01_pageindex_pipeline": (pageindex_pipeline, "PageIndex pipeline"),
    "02_baseline_pipeline":  (baseline_pipeline,  "Baseline RAG pipeline"),
    "03_eval_flow":          (eval_flow,          "Evaluation flow"),
}


def main():
    for name, (fn, title) in DIAGRAMS.items():
        result = fn()
        if len(result) == 5:
            boxes, edges, w, h, bands = result
        else:
            boxes, edges, w, h = result
            bands = None
        src = DRAWIO_DIR / f"{name}.drawio"
        src.write_text(emit_drawio(boxes, edges, w, h))
        out = IMG / f"{name}.png"
        render_png(boxes, edges, w, h, out, row_bands=bands, title=title)
        print(f"  {src.name}  +  {out.name}")
    print(f"\n{len(DIAGRAMS)} diagrams: source in post/drawio_src/, "
          f"PNGs in post/images/")


if __name__ == "__main__":
    main()
