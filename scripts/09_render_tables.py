"""Render the article's data tables as PNGs so Medium paste-from-HTML works.

Medium's editor doesn't reliably preserve <table> structure when pasted. PNGs
travel cleanly. We generate three:

  table_documents.png   — the 4-doc summary
  table_headline.png    — the 10-pipeline combined results
  table_per_doc.png     — accuracy per document × pipeline (subset shown in post)

Manual rectangle/text layout — matplotlib's `Table` doesn't size multi-line
header cells correctly.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent.parent / "post" / "images"
OUT.mkdir(parents=True, exist_ok=True)


HEADER_BG = "#1f2937"   # slate-800
HEADER_FG = "#f8fafc"   # slate-50
ROW_ALT = "#f1f5f9"     # slate-100
ROW_BG = "#ffffff"
HIGHLIGHT_BG = "#dcfce7"   # green-100
HIGHLIGHT_BORDER = "#16a34a"  # green-600
TEXT = "#0f172a"        # slate-900
GRID = "#cbd5e1"        # slate-300


def render_table(rows, headers, out_path,
                 col_widths_chars=None, highlight_rows=None,
                 first_col_align="left",
                 char_w=0.085, header_lh=0.28, row_h=0.42,
                 font_size=11, header_font_size=11, dpi=200):
    """Render rows + headers to a PNG using rectangles + text.

    col_widths_chars:  list of column widths in 'chars'. Auto from content if None.
    highlight_rows:    0-based data-row indices to tint green.
    first_col_align:   'left' or 'center' for the first column data cells.
    """
    n_cols = len(headers)
    # Compute char-widths per column from max line length anywhere in the column.
    # Bold cells render ~7% wider, so weight them.
    if col_widths_chars is None:
        col_widths_chars = []
        for j in range(n_cols):
            cells = [headers[j]] + [r[j] for r in rows]
            longest = 0
            for c in cells:
                stripped = _strip(c)
                weight = 1.08 if "**" in c or c == headers[j] else 1.0
                for line in stripped.split("\n"):
                    longest = max(longest, len(line) * weight)
            col_widths_chars.append(longest + 3)
    col_widths_in = [w * char_w for w in col_widths_chars]

    # Header height = max #lines in any header * header_lh + padding.
    header_lines = max(_strip(h).count("\n") + 1 for h in headers)
    header_h_in = header_lines * header_lh + 0.18

    # Total figure size.
    width_in = sum(col_widths_in) + 0.1
    height_in = header_h_in + len(rows) * row_h + 0.1

    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)
    ax.set_xlim(0, width_in)
    ax.set_ylim(0, height_in)
    ax.invert_yaxis()
    ax.set_axis_off()
    ax.set_position([0, 0, 1, 1])

    highlight_rows = set(highlight_rows or [])

    # Header.
    x_cursor = 0.05
    for j, h in enumerate(headers):
        w = col_widths_in[j]
        ax.add_patch(Rectangle((x_cursor, 0.05), w, header_h_in,
                               facecolor=HEADER_BG, edgecolor=GRID, linewidth=0.5))
        ax.text(x_cursor + w / 2, 0.05 + header_h_in / 2, _strip(h),
                ha="center", va="center", color=HEADER_FG,
                fontsize=header_font_size, weight="bold",
                linespacing=1.15)
        x_cursor += w

    # Data rows.
    y = 0.05 + header_h_in
    for i, row in enumerate(rows):
        is_highlight = i in highlight_rows
        bg = HIGHLIGHT_BG if is_highlight else (ROW_ALT if i % 2 else ROW_BG)
        x_cursor = 0.05
        for j, cell in enumerate(row):
            w = col_widths_in[j]
            edge = HIGHLIGHT_BORDER if is_highlight else GRID
            lw = 1.0 if is_highlight else 0.5
            ax.add_patch(Rectangle((x_cursor, y), w, row_h,
                                   facecolor=bg, edgecolor=edge, linewidth=lw))
            stripped = _strip(cell)
            is_bold = "**" in cell
            if j == 0 and first_col_align == "left":
                tx = x_cursor + 0.08
                ha = "left"
            else:
                tx = x_cursor + w / 2
                ha = "center"
            ax.text(tx, y + row_h / 2, stripped,
                    ha=ha, va="center", color=TEXT,
                    fontsize=font_size,
                    weight=("bold" if is_bold else "normal"),
                    linespacing=1.15)
            x_cursor += w
        y += row_h

    plt.savefig(out_path, bbox_inches="tight", dpi=dpi,
                facecolor="white", pad_inches=0.1)
    plt.close(fig)
    print(f"  wrote {out_path.name}  ({width_in:.1f} × {height_in:.1f} in)")


def _strip(s):
    return s.replace("**", "")


def main():
    # 1. Documents table
    render_table(
        headers=["Doc", "Pages", "Source", "Questions"],
        rows=[
            ["**Apple FY2024 10-K**", "121", "Apple IR", "25 (hand-written)"],
            ["**Berkshire Hathaway 2024 AR**", "150", "berkshirehathaway.com",
             "15 (hand-written)"],
            ["**AMD FY2022 10-K**", "121", "FinanceBench", "7"],
            ["**Boeing FY2022 10-K**", "190", "FinanceBench", "7"],
        ],
        out_path=OUT / "table_documents.png",
    )

    # 2. Headline 10-pipeline combined results — top 2 rows highlighted.
    render_table(
        headers=["Pipeline", "Correct", "Faithful", "Avg latency", "Eval cost"],
        rows=[
            ["**PageIndex · 5.4**", "**51 / 54 (94%)**", "83%", "5.5 s", "**$11.05**"],
            ["**Tuned · 5.4-mini + emb-large**", "50 / 54 (93%)", "**98%**",
             "1.1 s", "**$0.16**"],
            ["Naive · 5.4-mini + emb-large", "48 / 54 (89%)", "89%", "1.3 s", "$0.18"],
            ["Naive · 5.4 + emb-large",      "48 / 54 (89%)", "83%", "2.2 s", "$0.63"],
            ["Tuned · 5.4 + emb-large",      "47 / 54 (87%)", "81%", "1.9 s", "$0.57"],
            ["PageIndex · 5.4-mini",         "47 / 54 (87%)", "89%", "2.7 s", "$2.36"],
            ["Naive · 5.4 + emb-small",      "46 / 54 (85%)", "83%", "2.0 s", "$0.62"],
            ["Tuned · 5.4-mini + emb-small", "46 / 54 (85%)", "96%", "1.1 s", "$0.16"],
            ["Tuned · 5.4 + emb-small",      "44 / 54 (81%)", "89%", "1.8 s", "$0.55"],
            ["Naive · 5.4-mini + emb-small", "42 / 54 (78%)", "89%", "1.1 s", "$0.18"],
        ],
        highlight_rows=[0, 1],
        out_path=OUT / "table_headline.png",
    )

    # 3. Per-document accuracy. Multi-line headers fit naturally with manual layout.
    render_table(
        headers=["Document",
                 "PageIndex\n5.4",
                 "PageIndex\n5.4-mini",
                 "Tuned\n5.4-mini\n+ emb-large",
                 "Naive\n5.4-mini\n+ emb-large",
                 "Naive\n5.4-mini\n+ emb-small"],
        rows=[
            ["**Apple** (25 Qs)",     "25/25",   "25/25", "24/25", "24/25", "23/25"],
            ["**Berkshire** (15 Qs)", "15/15",   "13/15", "15/15", "14/15", "12/15"],
            ["**AMD** (7 Qs)",        "**7/7**", "6/7",   "6/7",   "5/7",   "3/7"],
            ["**Boeing** (7 Qs)",     "4/7",     "3/7",   "5/7",   "5/7",   "4/7"],
        ],
        out_path=OUT / "table_per_doc.png",
    )


if __name__ == "__main__":
    main()
