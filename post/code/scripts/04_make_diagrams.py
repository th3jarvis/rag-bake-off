"""Render Mermaid diagrams to PNG via the local mmdc CLI."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "post" / "images"
SRC = ROOT / "post" / "diagrams_src"
IMG.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)

DIAGRAMS = {
    "01_pageindex_pipeline.mmd": """flowchart LR
    A["📄 Apple 10-K<br/>(121 pages PDF)"] --> B["PDF parser<br/>(PyPDF2)"]
    B --> C["LLM tree builder<br/>(gpt-4o-2024-11-20)"]
    C --> D["📑 Hierarchical tree<br/>{title, summary, text}"]
    D -.cached.-> D
    Q["❓ Question"] --> R["LLM navigator<br/>(gpt-4o-mini)"]
    D --> R
    R --> S["Selected node IDs<br/>(1-3 nodes)"]
    S --> T["📑 Concatenated section text"]
    T --> U["LLM answerer<br/>(gpt-4o-mini)"]
    Q --> U
    U --> V["✅ Answer"]
    classDef llm fill:#fff5d6,stroke:#d4a017,stroke-width:2px
    classDef data fill:#e8f0ff,stroke:#3b6cb7
    class C,R,U llm
    class A,D,T,V data
""",
    "02_baseline_pipeline.mmd": """flowchart LR
    A["📄 Apple 10-K<br/>(121 pages PDF)"] --> B["pypdf text extract<br/>(per page)"]
    B --> C["Token chunker<br/>800 tok / 100 overlap"]
    C --> D["Embedder<br/>(text-embedding-3-small)"]
    D --> E["📦 FAISS index<br/>130 chunks"]
    E -.cached.-> E
    Q["❓ Question"] --> F["Embed query"]
    F --> G["Top-5 cosine search"]
    E --> G
    G --> H["📑 Top-5 chunk text"]
    H --> I["LLM answerer<br/>(gpt-4o-mini)"]
    Q --> I
    I --> V["✅ Answer"]
    classDef llm fill:#fff5d6,stroke:#d4a017,stroke-width:2px
    classDef data fill:#e8f0ff,stroke:#3b6cb7
    class D,F,I llm
    class A,E,H,V data
""",
    "03_eval_flow.mmd": """flowchart TD
    Q["📋 Eval set<br/>40 questions across 2 docs"]
    Q --> P1["PageIndex pipeline"]
    Q --> P2["Baseline RAG pipeline"]
    P1 --> R1["Answer + retrieved nodes<br/>+ tokens + latency"]
    P2 --> R2["Answer + retrieved chunks<br/>+ tokens + latency"]
    GT["📚 Hand-written ground truth"]
    R1 --> J["LLM judge<br/>(gpt-4o-mini)<br/>correct? faithful?"]
    R2 --> J
    GT --> J
    J --> M["📊 Metrics<br/>accuracy / latency / cost"]
""",
}


def main():
    if not shutil.which("mmdc"):
        print("mmdc not found; install with: npm i -g @mermaid-js/mermaid-cli", file=sys.stderr)
        sys.exit(1)
    for fname, body in DIAGRAMS.items():
        src = SRC / fname
        out = IMG / fname.replace(".mmd", ".png")
        src.write_text(body)
        # Render at 2x for retina; transparent background.
        subprocess.run(
            ["mmdc", "-i", str(src), "-o", str(out), "-w", "1600", "-H", "900",
             "-b", "white", "--scale", "2"],
            check=True,
        )
        print(f"  wrote {out.relative_to(ROOT)}")
    print(f"\n{len(DIAGRAMS)} diagrams in {IMG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
