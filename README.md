<h1 align="center">RAG bake-off on real 10-K filings</h1>

<p align="center">Ten RAG pipelines on four SEC filings and 54 hand-checked questions: tuned chunk-and-embed RAG against vectorless PageIndex.</p>

<p align="center">
  <a href="https://medium.com/data-science-collective/vectorless-rag-vs-every-flavour-of-vector-rag-a-head-to-head-on-real-10-ks-85a3f60f5754">Write-up</a> &nbsp;|&nbsp;
  <a href="#headline">Headline</a> &nbsp;|&nbsp;
  <a href="#azure-ai-search-rerun">Azure AI Search rerun</a> &nbsp;|&nbsp;
  <a href="results/">Results</a>
</p>

<p align="center"><img src="assets/banner.png" width="100%" alt="rag-bake-off banner"></p>

A ten-pipeline RAG bake-off on four real SEC filings (Apple FY2024, Berkshire 2024, AMD and Boeing FY2022), 54 hand-checked questions, scored by an LLM judge on correctness and faithfulness. It compares standard chunk-and-embed vector RAG against PageIndex (a vectorless, LLM-navigated table-of-contents tree), across a 2x2x2 matrix of chunking, answer model, and embedding model.

The full write-up, with charts and the per-question failure cases, is in [`post/`](post/).

## Headline

A well-tuned baseline RAG (recursive 500-token chunks, top-8, the larger embedding model, on a cheap answer model) hits 93% accuracy and 98% faithfulness at about $0.003 per question. The best vectorless pipeline scores 51/54 against 50/54, effectively a tie, at roughly 70 times the cost and with lower faithfulness (83%). The gap that matters lives in retrieval quality, not in the answer model.

## Azure AI Search rerun

The best baseline (recursive 500-token chunks, top-8, `text-embedding-3-large`, `gpt-5.4-mini` answers) rerun with Azure AI Search in place of FAISS. Same chunks, embeddings model, prompt, judge and 54 questions; only retrieval changes. The index runs on the Azure AI Search free tier, semantic ranker included, so retrieval itself cost nothing.

| Retrieval | Correct | Faithful | Median latency | Eval cost |
| --- | --- | --- | --- | --- |
| FAISS exact vector (original) | 50/54 | 53/54 | 1.10 s | $0.16 |
| Azure AI Search vector | 49/54 | 49/54 | 1.17 s | $0.16 |
| Azure AI Search hybrid (BM25 + vector) | 50/54 | 51/54 | 1.19 s | $0.16 |
| Azure AI Search hybrid + semantic ranker | 50/54 | 50/54 | 1.20 s | $0.16 |

On this corpus the retrievers are within one question of each other, which is inside judge noise. Hybrid search was the only pipeline to answer "How does the 10-K describe Apple Intelligence?", an exact-phrase lookup where keyword matching helps. The semantic ranker kept that gain but did not add to the total. Two FinanceBench questions (AMD quick ratio, Boeing effective tax rate) fail under every retriever, so the choice of retriever does not explain them.

Reproduce with `config/azure_search.yaml` and `scripts/10_azure_search.py` (`build`, then `eval`), with `AZURE_SEARCH_KEY` set, then `scripts/03_score.py`.

## Layout

- `src/`: bake-off pipelines (baseline vector RAG and PageIndex)
- `scripts/`: build indexes, run eval, score, render charts and tables
- `results/`: per-question scored runs and the comparison report
- `data/`: the four source filings and the FinanceBench questions
- `post/`: the write-up and its figures

## Reproducing

Uses [uv](https://docs.astral.sh/uv/) and an OpenAI key in `OPENAI_API_KEY`. The scripts never read keys from files. With the [1Password CLI](https://developer.1password.com/docs/cli/), copy `config/secrets.op.example` to `config/secrets.op`, point it at your vault item, and the key is injected at run time without being written to disk:

```bash
uv sync
op run --env-file=config/secrets.op -- uv run python scripts/01_build_indexes.py
op run --env-file=config/secrets.op -- uv run python scripts/02_run_eval.py
op run --env-file=config/secrets.op -- uv run python scripts/03_score.py
```

Without 1Password, export `OPENAI_API_KEY` and drop the `op run ... --` prefix.

## Related

A follow-on study takes the same questions and asks the other architectural question, RAG versus fine-tuning: [github.com/th3jarvis/rag-vs-finetune](https://github.com/th3jarvis/rag-vs-finetune). Short version: fine-tuning a small model on the documents closed-book scored 0% on held-out questions while RAG hit 94%.

## Notes

Regenerable binary artifacts (FAISS indexes, the intro video) are gitignored. The per-question scored runs are kept so the numbers are auditable without a rerun.

## Licence

Our code is released under the [MIT License](LICENSE). Bundled third-party material keeps its own terms:

- `pageindex/`: [PageIndex](https://github.com/VectifyAI/PageIndex) by Vectify AI, [MIT License](pageindex/LICENSE).
- `data/financebench/questions.jsonl`, and the FinanceBench questions and answers repeated in `src/`, `post/` and `results/`: [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) by Patronus AI, CC BY-NC 4.0 (non-commercial use only).
- The company filings in `data/` belong to their respective companies.
