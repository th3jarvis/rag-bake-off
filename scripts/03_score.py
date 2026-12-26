"""LLM-judge scoring + comparison report. Scores ALL runs_*.jsonl files found
across (doc, config) pairs and emits a 4-pipeline comparison."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tabulate import tabulate

from src.common import JUDGE_MODEL, RESULTS, Usage, chat

REPORT_PATH = RESULTS / "comparison.md"
# 10-pipeline matrix:  PageIndex × {mini, full}  +  Baseline {naive, tuned} × {mini, full} × {emb-small, emb-large}
PIPELINES = [
    "pi_small", "pi_large",
    "bl_small", "bl_bn_ml", "bl_bn_fs", "bl_large",
    "bl_bt_ms", "bl_tuned", "bl_bt_fs", "bl_bt_fl",
    "azs_vector", "azs_hybrid", "azs_semantic",
]
PIPELINE_LABELS = {
    "pi_small":  "PageIndex 5.4-mini",
    "pi_large":  "PageIndex 5.4",
    "bl_small":  "Baseline naive · 5.4-mini + emb-small",
    "bl_bn_ml":  "Baseline naive · 5.4-mini + emb-large",
    "bl_bn_fs":  "Baseline naive · 5.4 + emb-small",
    "bl_large":  "Baseline naive · 5.4 + emb-large",
    "bl_bt_ms":  "Baseline tuned · 5.4-mini + emb-small",
    "bl_tuned":  "Baseline tuned · 5.4-mini + emb-large",
    "bl_bt_fs":  "Baseline tuned · 5.4 + emb-small",
    "bl_bt_fl":  "Baseline tuned · 5.4 + emb-large",
    "azs_vector":   "Azure AI Search vector, tuned",
    "azs_hybrid":   "Azure AI Search hybrid, tuned",
    "azs_semantic": "Azure AI Search hybrid + semantic ranker, tuned",
}


def pipeline_key(r: dict) -> str:
    if r["pipeline"].startswith("azs_"):
        return r["pipeline"]
    short = "pi" if r["pipeline"] == "pageindex" else "bl"
    return f"{short}_{r.get('config', 'small')}"


JUDGE_PROMPT = """You are evaluating a QA system's answer against a known ground truth.

Question: {question}

Ground truth: {ground_truth}

System answer: {answer}

Score the system answer on two binary criteria:
- "correct": 1 if it agrees with ground truth on the substantive facts. Minor
  wording differences or extra detail are OK. Wrong number, missing key fact,
  fabricated claim, or "Not in document" when ground truth has the answer = 0.
- "faithful": 1 if every claim in the answer is plausibly grounded in the
  source document (no obvious hallucinations). 0 if it includes invented
  numbers or contradicts ground truth.

Return ONLY JSON:
{{"correct": 0 or 1, "faithful": 0 or 1, "reason": "<one short sentence>"}}"""


def judge(record, usage):
    raw = chat(
        JUDGE_MODEL,
        [{"role": "user", "content": JUDGE_PROMPT.format(
            question=record["question"],
            ground_truth=record["ground_truth"],
            answer=record["answer"],
        )}],
        usage,
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(raw)


def stats(rows):
    n = len(rows)
    if not n:
        return None
    correct = sum(r["judge"]["correct"] for r in rows)
    faithful = sum(r["judge"]["faithful"] for r in rows)
    lat = [r["latency_ms"] for r in rows]
    return {
        "n": n, "correct": correct, "faithful": faithful,
        "acc": correct / n, "faith": faithful / n,
        "lat_avg": int(statistics.mean(lat)),
        "lat_med": int(statistics.median(lat)),
        "cost": sum(r["usage"]["cost_usd"] for r in rows),
        "prompt_t": sum(r["usage"]["prompt_tokens"] for r in rows),
        "compl_t": sum(r["usage"]["completion_tokens"] for r in rows),
        "embed_t": sum(r["usage"]["embed_tokens"] for r in rows),
    }


def score_all_runs():
    runs_files = sorted(p for p in RESULTS.glob("runs_*.jsonl")
                        if "_scored" not in p.name)
    judge_usage = Usage()
    all_scored = []
    for runs_file in runs_files:
        scored_file = runs_file.with_name(runs_file.stem + "_scored.jsonl")
        if scored_file.exists():
            print(f"  using cached {scored_file.name}")
            all_scored.extend(json.loads(l) for l in scored_file.open())
            continue
        runs = [json.loads(l) for l in runs_file.open()]
        print(f"  scoring {len(runs)} runs from {runs_file.name}")
        out = scored_file.open("w")
        for r in runs:
            r.setdefault("config", "small")
            r["judge"] = judge(r, judge_usage)
            out.write(json.dumps(r) + "\n")
        out.close()
        all_scored.extend(runs)
    if judge_usage.cost_usd():
        print(f"  judge cost: ${judge_usage.cost_usd():.4f}")
    return all_scored


def render_table(runs, label="combined"):
    by = defaultdict(list)
    for r in runs:
        by[pipeline_key(r)].append(r)
    cols = [k for k in PIPELINES if by[k]]
    rows = [
        ["n questions"] + [stats(by[k])["n"] for k in cols],
        ["Correct"] + [f"{stats(by[k])['correct']}/{stats(by[k])['n']} "
                       f"({stats(by[k])['acc']:.0%})" for k in cols],
        ["Faithful"] + [f"{stats(by[k])['faithful']}/{stats(by[k])['n']} "
                        f"({stats(by[k])['faith']:.0%})" for k in cols],
        ["Avg latency / Q (ms)"] + [stats(by[k])["lat_avg"] for k in cols],
        ["Median latency"] + [stats(by[k])["lat_med"] for k in cols],
        ["Total prompt tokens"] + [f"{stats(by[k])['prompt_t']:,}" for k in cols],
        ["Total completion tokens"] + [f"{stats(by[k])['compl_t']:,}" for k in cols],
        ["Total embed tokens"] + [f"{stats(by[k])['embed_t']:,}" for k in cols],
        ["Total eval cost (USD)"] + [f"${stats(by[k])['cost']:.4f}" for k in cols],
    ]
    headers = ["Metric"] + [PIPELINE_LABELS[k] for k in cols]
    return tabulate(rows, headers=headers, tablefmt="github")


def render_bucket_table(runs):
    by = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by[pipeline_key(r)][r["bucket"]].append(r)
    buckets = ["lookup", "multi_section", "numeric_table"]
    cols = [k for k in PIPELINES if by[k]]
    rows = []
    for bucket in buckets:
        if not any(by[k][bucket] for k in cols):
            continue
        rows.append([bucket] + [
            f"{sum(r['judge']['correct'] for r in by[k][bucket])}/{len(by[k][bucket])}"
            for k in cols
        ])
    return tabulate(rows, headers=["bucket"] + [PIPELINE_LABELS[k] for k in cols],
                    tablefmt="github")


def main():
    print("scoring...")
    runs = score_all_runs()
    print(f"\ntotal scored: {len(runs)}")

    docs = sorted({r["doc"] for r in runs})
    md = ["# RAG bake-off: pipeline comparison", ""]
    n_q = len({(r["doc"], r["id"]) for r in runs})
    n_p = len({pipeline_key(r) for r in runs})
    md.append(f"**Documents:** {', '.join(docs)} ({n_q} questions x {n_p} pipelines)")
    md.append(f"**Judge:** {JUDGE_MODEL}")
    md.append("")

    print("\n=== COMBINED ===")
    table = render_table(runs)
    print(table)
    md += ["## Combined results", "", table, ""]

    for d in docs:
        sub = [r for r in runs if r["doc"] == d]
        print(f"\n=== {d.upper()} ===")
        print(render_table(sub))
        print()
        print(render_bucket_table(sub))
        md += [f"## {d.title()}", "", render_table(sub), "",
               "Accuracy by bucket:", "", render_bucket_table(sub), ""]

    REPORT_PATH.write_text("\n".join(md))
    print(f"\nwrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
