"""Render the RAG-vs-fine-tune decision table as a PNG, in the same style as
the bake-off's table_headline.png. RAG-default rows are tinted green.

No middle-dots or other banned glyphs in cell text.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "render_tables", ROOT / "scripts" / "09_render_tables.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)

OUT = ROOT.parent / "how-to-finetune" / "images"
OUT.mkdir(parents=True, exist_ok=True)

rt.render_table(
    headers=["Your situation", "Do this", "Grounded in the bake-off data"],
    rows=[
        ["**Answer from documents, citably**", "**Tuned RAG, no fine-tune**",
         "93% correct, 98% faithful, $0.003 per question"],
        ["**Data changes every quarter**", "**RAG, full stop**",
         "Edit a document beats a retraining cycle"],
        ["**Cannot tolerate invented numbers**", "**RAG you can audit**",
         "Naive vector search faked a $318B figure when it missed"],
        ["Need a strict output format", "Fine-tune (LoRA), keep RAG for facts",
         "Behaviour belongs in weights, facts in context"],
        ["Need a consistent house voice", "Fine-tune (LoRA)",
         "Prompting drifts across thousands of calls"],
        ["Huge volume, stable corpus", "Fine-tune to cut per-call cost",
         "Front-loaded cost amortises; no break-even if data moves"],
        ["Need behaviour AND fresh facts", "Both: adapter plus retrieval",
         "Each mechanism does the half it is good at"],
    ],
    highlight_rows=[0, 1, 2],
    out_path=OUT / "decision_table.png",
)
print("done")
