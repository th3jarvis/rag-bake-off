# rag-bake-off

A ten-pipeline RAG bake-off on four real SEC filings (Apple FY2024, Berkshire 2024, AMD and Boeing FY2022), 54 hand-checked questions, scored by an LLM judge on correctness and faithfulness. It compares standard chunk-and-embed vector RAG against PageIndex (a vectorless, LLM-navigated table-of-contents tree), across a 2x2x2 matrix of chunking, answer model, and embedding model.

The full write-up, with charts and the per-question failure cases, is in [`post/`](post/).

## Headline

A well-tuned baseline RAG (recursive 500-token chunks, top-8, the larger embedding model, on a cheap answer model) hits 93% accuracy and 98% faithfulness at about $0.003 per question. The best vectorless pipeline scores 51/54 against 50/54, effectively a tie, at roughly 70 times the cost and with lower faithfulness (83%). The gap that matters lives in retrieval quality, not in the answer model.

## Layout

- `src/`: bake-off pipelines (baseline vector RAG and PageIndex)
- `scripts/`: build indexes, run eval, score, render charts and tables
- `results/`: per-question scored runs and the comparison report
- `data/`: the four source filings and the FinanceBench questions
- `post/`: the write-up and its figures

## Reproducing

Uses [uv](https://docs.astral.sh/uv/) and an OpenAI-compatible key.

```bash
uv sync
uv run python scripts/01_build_indexes.py
uv run python scripts/02_run_eval.py
uv run python scripts/03_score.py
```

## Related

A follow-on study takes the same questions and asks the other architectural question, RAG versus fine-tuning: [github.com/th3jarvis/rag-vs-finetune](https://github.com/th3jarvis/rag-vs-finetune). Short version: fine-tuning a small model on the documents closed-book scored 0% on held-out questions while RAG hit 94%.

## Notes

Regenerable binary artifacts (FAISS indexes, the intro video) are gitignored. The per-question scored runs are kept so the numbers are auditable without a rerun.

## Licence

Our code is released under the [MIT License](LICENSE). Bundled third-party material keeps its own terms:

- `pageindex/`: [PageIndex](https://github.com/VectifyAI/PageIndex) by Vectify AI, [MIT License](pageindex/LICENSE).
- `data/financebench/questions.jsonl`, and the FinanceBench questions and answers repeated in `src/`, `post/` and `results/`: [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) by Patronus AI, CC BY-NC 4.0 (non-commercial use only).
- The company filings in `data/` belong to their respective companies.
