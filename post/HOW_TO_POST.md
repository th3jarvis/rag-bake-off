# How to publish this on Medium

Everything you need is in this folder.

```
post/
├── article.md                  the post in Markdown — paste straight into Medium
├── rag_bakeoff_intro.mp4       ~18s motion-graphics hero (creative intro)
├── rag_bakeoff_intro.gif       same as above, GIF for inline drag-and-drop
├── images/                     8 PNGs (3 architecture diagrams + 5 charts)
├── drawio_src/                 .drawio sources — open at app.diagrams.net to edit
├── code/                       full src + scripts (self-contained reproducer)
└── HOW_TO_POST.md              you are here
```

## What's in the post

10 pipelines × 4 documents × 54 questions = 540 individual eval runs across the matrix.

**Pipelines (a 2 × 2 × 2 baseline matrix plus PageIndex × 2):**

1. **PageIndex · 5.4** — vectorless, full-fat model
2. **PageIndex · 5.4-mini** — vectorless, cheap model
3. **Naive · 5.4-mini + emb-small** — fixed 800-tok chunks, top-5, `text-embedding-3-small`, `gpt-5.4-mini` (the floor)
4. **Naive · 5.4-mini + emb-large** — same chunking, larger embeddings
5. **Naive · 5.4 + emb-small** — same chunking, full answer model
6. **Naive · 5.4 + emb-large** — same chunking, both upgraded
7. **Tuned · 5.4-mini + emb-small** — recursive 500/50 chunks, top-8, `text-embedding-3-small`, `gpt-5.4-mini`
8. **Tuned · 5.4-mini + emb-large** — recursive 500/50, top-8, `text-embedding-3-large`, `gpt-5.4-mini` (**the dark horse — 93% accuracy at 1/70th the cost of PageIndex 5.4**)
9. **Tuned · 5.4 + emb-small** — recursive 500/50, top-8, `text-embedding-3-small`, `gpt-5.4`
10. **Tuned · 5.4 + emb-large** — recursive 500/50, top-8, both upgraded

**Documents:**

- Apple FY2024 10-K — 121 pages, hand-written eval (25 Qs)
- Berkshire Hathaway 2024 AR — 150 pages, hand-written eval (15 Qs)
- AMD FY2022 10-K — from FinanceBench (7 Qs)
- Boeing FY2022 10-K — from FinanceBench (7 Qs)

**Charts (in `images/`):**

- `chart_heatmap.png` — 10 × 4 grid of accuracy %, the headline visual
- `chart_pareto.png` — log-scale cost vs accuracy, shows the frontier
- `chart_accuracy_per_doc.png` — grouped bars per pipeline, for each doc
- `chart_cost.png` — log-scale eval cost per doc
- `chart_latency.png` — boxplot of per-query latency

The article reports on **real OpenAI prices** as of May 2026 (gpt-5.4 at $2.50/$15.00 per 1M tokens, gpt-5.4-mini at $0.75/$4.50, embeddings 3-small at $0.02 and 3-large at $0.13).

## Pasting into Medium (~5 min)

**Important:** Medium's editor does NOT parse pasted Markdown. If you paste `article.md` directly, you'll see literal `#`, `##`, backticks, etc. Use the rendered HTML instead — Medium accepts rich text from a browser correctly.

1. In your terminal: `open post/article.html` (this opens the rendered article in your default browser).
2. In the browser tab: click into the article, **Cmd-A** to select all, **Cmd-C** to copy.
3. Open [Medium](https://medium.com), click your avatar → **Write a story**.
4. Click into the body and **Cmd-V** — headings, bold, italic, lists, tables, code blocks, and the horizontal rules will all render correctly.
5. **Title**: cut the first line (the H1) out of the body and paste it into Medium's title field. **Subtitle**: cut the italic intro paragraph and paste it into Medium's subtitle field (click below the title — Medium auto-creates the subtitle slot).
6. The image references won't auto-resolve (they point to local files). For each spot where there's a missing-image placeholder or `![…]` line:
   - Click that line in the editor.
   - Click the `+` button → image icon.
   - Drag the matching file from `images/` (or `rag_bakeoff_intro.gif` for the opening) into the editor.
   - Delete the now-redundant placeholder.
7. **Save as Draft** (top-right). **Don't publish yet** — preview it first.
8. Hit **Preview** and read it back. Check the 8 visuals render in order, the tables don't break, the code block looks right, and the GIF autoplays at the top.
9. Tags (Medium allows up to 5): `Machine Learning`, `RAG`, `LLM`, `OpenAI`, `Python`.
10. Click **Publish**.

### If the HTML needs to be regenerated

```bash
cd post && pandoc article.md -f markdown -t html5 --standalone \
  --metadata title="RAG bake-off" -o article.html
```

(Re-run this any time you edit `article.md`.)

### Alternative: Medium's "Import a story" feature

Medium also lets you import from a public URL (Gist, GitHub raw, etc.). If you'd prefer that flow:

1. Push `article.md` to a public Gist.
2. In Medium: click your avatar → **Stories** → **⋮** menu → **Import a story** → paste the Gist's raw URL.
3. Medium will import + auto-format. You'll still need to drag-and-drop the local images.

## Editing the diagrams

The architecture diagrams (`01_pageindex_pipeline`, `02_baseline_pipeline`, `03_eval_flow`) come in two forms:

- **PNG** in `images/` — what gets embedded in the post.
- **`.drawio` source** in `drawio_src/` — open at https://app.diagrams.net,
  drop the `.drawio` file in, edit anything (colours, text, layout), then
  File → Export as → PNG to overwrite the file in `images/`.

Re-running `uv run scripts/06_make_drawio.py` (in `code/`) regenerates both from the Python source if you'd rather edit code than draw.

## Editing the video

- **`rag_bakeoff_intro.gif`** — drop it in at the position shown in `article.md`. It autoplays inline on Medium.
- **`rag_bakeoff_intro.mp4`** — higher quality. Upload to YouTube (unlisted is fine), then paste the URL in the Medium editor — Medium auto-embeds. Replace the GIF reference if you do this.

To change the intro pacing, copy or numbers, edit `code/scripts/08_make_intro.py` and re-run.

## Re-running the eval

Inside `code/`:

```bash
uv sync

# Build indexes (per doc, per config). For docs without a clean TOC,
# add --baseline-only to skip the PageIndex tree build. Configs in
# CONFIGS: small, large, tuned, bn_ml, bn_fs, bt_ms, bt_fs, bt_fl.
# Only `small` and `large` run PageIndex; the rest are baseline-only.
uv run scripts/01_build_indexes.py apple small
uv run scripts/01_build_indexes.py amd small --baseline-only

# Run eval (per doc, per config). Same --baseline-only flag.
uv run scripts/02_run_eval.py apple small
uv run scripts/02_run_eval.py amd small --baseline-only

# Score every runs_*.jsonl file in results/
uv run scripts/03_score.py

# Re-render charts and diagrams
uv run scripts/05_make_charts.py
uv run scripts/06_make_drawio.py
```

The data PDFs aren't bundled in `code/` (size). Apple's 10-K is at <https://s2.q4cdn.com/470004039/files/doc_earnings/2024/q4/filing/10-Q4-2024-As-Filed.pdf>; Berkshire's at <https://www.berkshirehathaway.com/2024ar/2024ar.pdf>; AMD and Boeing PDFs are in <https://github.com/patronus-ai/financebench/tree/main/pdfs>.

## Title alternatives, if you want to A/B

Curiosity-gap leads (current default first):

- "I asked ten RAG pipelines the same 54 finance questions. Here's where each one broke."
- "Ten RAG pipelines, four real 10-Ks, one weekend — the result wasn't what I expected."
- "Vectorless RAG vs every flavour of vector RAG: a head-to-head on real 10-Ks."
- "I ran a $13 RAG bake-off on four 10-Ks. One pipeline invented $318 billion."
- "I built every RAG you've considered shipping and asked them all the same questions."

Reveal-the-punchline alternatives (give it away in the title, optimise for click-decisiveness):

- "PageIndex beats tuned vector RAG by one question — at 70× the cost."
- "A well-tuned baseline RAG matches PageIndex on 10-Ks at 1/70th the cost."

## Suggested subtitle

*A bake-off between PageIndex (a vectorless, LLM-navigated TOC tree) and eight flavours of standard chunk-and-embed RAG. Apple FY2024, Berkshire Hathaway 2024, plus AMD and Boeing from FinanceBench. With diagrams, code, and the questions where each one breaks.*
