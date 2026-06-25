# rag-bake-off

Two connected pieces of work on retrieval and fine-tuning over real financial filings:

1. **A ten-pipeline RAG bake-off** on four SEC filings (Apple FY2024, Berkshire 2024, AMD and Boeing FY2022), 54 hand-checked questions, scored by an LLM judge on correctness and faithfulness.
2. **A measured RAG-vs-fine-tuning head-to-head** (`experiment/`): fine-tune a model on the documents, then answer the same held-out questions closed-book, and compare against RAG.

## The headline result

Same 17 held-out finance questions, same `gpt-5.4-mini` judge:

| Condition | Correct | Faithful |
|---|---|---|
| gpt-5.4-mini + RAG | 94% | 100% |
| Claude Haiku 4.5 + RAG | 88% | 76% |
| gpt-5.4-mini, closed-book | 41% | 71% |
| Claude Haiku 4.5, closed-book | 12% | 82% |
| Qwen2.5-3B, closed-book | 6% | 94% |
| Qwen2.5-3B, fine-tuned, closed-book | 0% | 18% |

Retrieval lifts every model. Fine-tuning a small model on the documents closed-book scored zero on held-out questions and tripled its hallucination rate: it memorised the training answers and fabricated on everything else. For getting facts out of documents, RAG wins by a margin that is not close. Fine-tune for behaviour and format; retrieve for what the model needs to know.

## Layout

- `src/` — bake-off pipelines (baseline vector RAG and PageIndex)
- `scripts/` — build indexes, run eval, score, render charts and tables
- `results/` — per-question scored runs and the comparison report
- `data/` — the four source filings and the FinanceBench questions
- `experiment/` — the fine-tuning head-to-head (MLX LoRA train + Azure/OpenRouter eval); see `experiment/README.md`
- `post/` — the bake-off write-up and its figures

## Reproducing

Uses [uv](https://docs.astral.sh/uv/). The bake-off needs an OpenAI-compatible key; the experiment uses Azure OpenAI for judging, OpenRouter for Claude, and trains locally via MLX on Apple Silicon.

```bash
uv sync
uv run python scripts/01_build_indexes.py
uv run python scripts/02_run_eval.py
uv run python scripts/03_score.py

cd experiment
uv sync
uv run python build_data.py
uv run python train_local.py
uv run python eval_all.py --conditions rag,base_azure,base_local,ft_local
uv run python claude_conditions.py
uv run python make_report.py
```

## Notes

Regenerable binary artifacts (FAISS indexes, the trained adapter, the intro video) are gitignored. The per-question scored runs and results are kept so the numbers are auditable without a rerun.
