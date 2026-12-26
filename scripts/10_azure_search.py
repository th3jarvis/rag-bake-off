"""Build the Azure AI Search index and run the question sets through it.

    AZURE_SEARCH_KEY=... uv run scripts/10_azure_search.py build
    AZURE_SEARCH_KEY=... uv run scripts/10_azure_search.py eval

`eval` writes results/runs_<doc>_azs.jsonl, which 03_score.py picks up.
"""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import pipe_azsearch
from src.common import RESULTS, Usage

run_eval = importlib.import_module("scripts.02_run_eval")


def build() -> None:
    usage = Usage()
    pipe_azsearch.create_index()
    for doc in pipe_azsearch.SETTINGS["docs"]:
        n = pipe_azsearch.upload_doc(doc, usage)
        print(f"[{doc}] uploaded {n} chunks")
    print(f"embedding cost: ${usage.cost_usd():.4f}")


def evaluate() -> None:
    for doc in pipe_azsearch.SETTINGS["docs"]:
        questions = run_eval.load_questions(doc)
        path = RESULTS / f"runs_{doc}_azs.jsonl"
        with path.open("w") as out:
            for i, q in enumerate(questions, 1):
                for mode in pipe_azsearch.SETTINGS["modes"]:
                    r = pipe_azsearch.query(q["question"], doc, mode)
                    r.update({"doc": doc, "id": q["id"], "bucket": q["bucket"],
                              "ground_truth": q["ground_truth"]})
                    out.write(json.dumps(r) + "\n")
                    print(f"[{doc} {i}/{len(questions)}] {mode}: {r['answer'][:90]!r}")
                out.flush()
        print(f"wrote {path}")


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
