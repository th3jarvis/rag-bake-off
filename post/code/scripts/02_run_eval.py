"""Run a question set through both pipelines for (doc, config).

    uv run scripts/02_run_eval.py [doc_name] [config]

Writes results/runs_<doc>_<config>.jsonl.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import pipe_baseline, pipe_pageindex
from src.common import CONFIGS, PAGEINDEX_CONFIGS, RESULTS


def load_questions(name: str):
    if name == "apple":
        from src.questions import QUESTIONS
        return QUESTIONS
    if name == "berkshire":
        from src.questions_brk import QUESTIONS
        return QUESTIONS
    if name in ("amd", "boeing"):
        from src.questions_financebench import for_alias
        return for_alias(name)
    raise SystemExit(f"unknown doc: {name}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    baseline_only = "--baseline-only" in flags
    name = args[0] if len(args) > 0 else "apple"
    config = args[1] if len(args) > 1 else "small"
    if config not in CONFIGS:
        sys.exit(f"unknown config: {config}")
    runs_path = RESULTS / f"runs_{name}_{config}.jsonl"
    questions = load_questions(name)

    run_pi = config in PAGEINDEX_CONFIGS and not baseline_only
    tree = pipe_pageindex.load_tree(name, config) if run_pi else None
    index, chunks = pipe_baseline.load_index(name, config)
    print(f"[{name}/{config}] loaded baseline index ({len(chunks)} chunks)"
          f"{', tree' if run_pi else ''}, {len(questions)} questions")

    out = runs_path.open("w")
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {q['id']} ({q['bucket']}): {q['question']}")

        if run_pi:
            pi = pipe_pageindex.query(q["question"], tree, config=config)
            pi.update({"doc": name, "id": q["id"], "bucket": q["bucket"],
                       "ground_truth": q["ground_truth"]})
            out.write(json.dumps(pi) + "\n")
            print(f"  PageIndex: {pi['latency_ms']}ms, ${pi['usage']['cost_usd']:.4f}, "
                  f"nodes={pi['retrieved']}")
            print(f"    -> {pi['answer'][:120]}")

        bl = pipe_baseline.query(q["question"], index, chunks, config=config)
        bl.update({"doc": name, "id": q["id"], "bucket": q["bucket"],
                   "ground_truth": q["ground_truth"]})
        out.write(json.dumps(bl) + "\n")
        print(f"  Baseline:  {bl['latency_ms']}ms, ${bl['usage']['cost_usd']:.4f}, "
              f"chunks={bl['retrieved']}")
        print(f"    -> {bl['answer'][:120]}")
        out.flush()
    out.close()
    print(f"\nwrote {runs_path}")


if __name__ == "__main__":
    main()
