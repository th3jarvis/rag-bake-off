"""Build (and cache) both indexes for a (doc, config) pair.

    uv run scripts/01_build_indexes.py [doc_name] [config]

doc_name in {apple, berkshire}; config in {small, large}.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import CONFIGS, DATA, PAGEINDEX_CONFIGS, RESULTS, Usage
from src.pipe_baseline import build_index as build_baseline, chunks_path, index_path
from src.pipe_pageindex import build_tree, tree_path


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    baseline_only = "--baseline-only" in flags
    name = args[0] if len(args) > 0 else "apple"
    config = args[1] if len(args) > 1 else "small"
    if config not in CONFIGS:
        sys.exit(f"unknown config {config}; pick from {list(CONFIGS)}")
    cfg = CONFIGS[config]
    pdf_paths = {
        "apple":     DATA / "apple-10k.pdf",
        "berkshire": DATA / "brk-ar2024.pdf",
        "amd":       DATA / "financebench" / "AMD_2022_10K.pdf",
        "boeing":    DATA / "financebench" / "BOEING_2022_10K.pdf",
    }
    pdf_path = pdf_paths[name]

    print(f"doc: {name}    config: {config}")
    print(f"  build_model   = {cfg.build_model}")
    print(f"  retrieve/answer = {cfg.retrieve_model} / {cfg.answer_model}")
    print(f"  embed_model   = {cfg.embed_model}")
    print(f"PDF: {pdf_path} ({pdf_path.stat().st_size/1024:.0f} KB)")

    if config not in PAGEINDEX_CONFIGS or baseline_only:
        reason = "--baseline-only flag" if baseline_only else f"{config} is baseline-only"
        print(f"[PageIndex] skipped ({reason})")
    else:
        tp = tree_path(name, config)
        if tp.exists():
            tree = json.loads(tp.read_text())
            print(f"[PageIndex] cached at {tp.name} ({tp.stat().st_size/1024:.0f} KB)")
        else:
            print(f"[PageIndex] building tree with {cfg.build_model} ...")
            t0 = time.perf_counter()
            tree = build_tree(pdf_path, name=name, config=config)
            print(f"[PageIndex] built in {time.perf_counter()-t0:.0f}s -> {tp.name}")

        def count_nodes(structure):
            return sum(1 + count_nodes(n.get("nodes") or []) for n in structure)
        print(f"[PageIndex] tree nodes: {count_nodes(tree['structure'])}")

    ip = index_path(name, config)
    cp = chunks_path(name, config)
    if ip.exists() and cp.exists():
        n_chunks = sum(1 for _ in cp.open())
        print(f"[Baseline] cached {ip.name} with {n_chunks} chunks")
    else:
        print(f"[Baseline] embedding with {cfg.embed_model} ...")
        u = Usage()
        t0 = time.perf_counter()
        _, chunks = build_baseline(pdf_path, name=name, config=config, usage=u)
        print(f"[Baseline] built {len(chunks)} chunks in {time.perf_counter()-t0:.1f}s, "
              f"${u.cost_usd():.4f}")

    print("Done.")


if __name__ == "__main__":
    main()
