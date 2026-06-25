"""One-off helper to extract per-page text from the 10-K for question-writing."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pypdf import PdfReader

from src.common import PDF_PATH, RESULTS

reader = PdfReader(str(PDF_PATH))
pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
out = RESULTS / "pages.jsonl"
with out.open("w") as f:
    for n, t in pages:
        f.write(json.dumps({"page": n, "chars": len(t), "text": t}) + "\n")
print(f"wrote {len(pages)} pages -> {out}")
print("page_count:", len(pages))
print("total_chars:", sum(len(t) for _, t in pages))
