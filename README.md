<div align="center">

<h1>RAG bake-off on real 10-K filings</h1>

<p><b>Ten RAG pipelines on four SEC filings and 54 hand-checked questions: tuned chunk-and-embed RAG against vectorless PageIndex, then rerun on Azure AI Search.</b></p>

<p>
  <a href="https://medium.com/data-science-collective/vectorless-rag-vs-every-flavour-of-vector-rag-a-head-to-head-on-real-10-ks-85a3f60f5754"><img src="https://img.shields.io/badge/Medium-write--up-000000?style=for-the-badge&logo=medium&logoColor=white" alt="Medium: write-up"></a>
  <a href="results/comparison.md"><img src="https://img.shields.io/badge/Results-comparison-257de0?style=for-the-badge" alt="Results: comparison"></a>
  <a href="#azure-ai-search-rerun"><img src="https://img.shields.io/badge/Azure%20AI%20Search-rerun-0078D4?style=for-the-badge" alt="Azure AI Search: rerun"></a>
  <a href="post/"><img src="https://img.shields.io/badge/Post-charts-f47230?style=for-the-badge" alt="Post: charts"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="python: 3.11+"></a>
  <a href="#azure-ai-search-rerun"><img src="https://img.shields.io/badge/retrieval-FAISS%20and%20Azure%20AI%20Search-0078D4?style=flat-square" alt="retrieval: FAISS and Azure AI Search"></a>
  <a href="#reproducing"><img src="https://img.shields.io/badge/secrets-1Password%20CLI-0094F5?style=flat-square&logo=1password&logoColor=white" alt="secrets: 1Password CLI"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/deps-uv-DE5FE9?style=flat-square&logo=uv&logoColor=white" alt="deps: uv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-yellow?style=flat-square" alt="licence: MIT"></a>
</p>

</div>

<p align="center"><img src="assets/banner.png" width="100%" alt="rag-bake-off banner"></p>

A ten-pipeline RAG bake-off on four real SEC filings (Apple FY2024, Berkshire 2024, AMD and Boeing FY2022), 54 hand-checked questions, scored by an LLM judge on correctness and faithfulness. It compares standard chunk-and-embed vector RAG against PageIndex (a vectorless, LLM-navigated table-of-contents tree), across a 2x2x2 matrix of chunking, answer model, and embedding model.

The full write-up, with charts and the per-question failure cases, is in [`post/`](post/).

- **Ten pipelines, four real filings, 54 hand-checked questions.** Apple FY2024, Berkshire 2024, AMD and Boeing FY2022, scored by an LLM judge on correctness and faithfulness.
- **Tuned vector RAG: 50/54 correct and 53/54 faithful** at about $0.003 per question, with recursive 500-token chunks, top-8 and the larger embedding model.
- **Vectorless PageIndex: 51/54, effectively a tie,** at roughly 70 times the cost and with lower faithfulness (83%).
- **Azure AI Search changes nothing that matters.** Vector, hybrid and semantic-ranker retrieval all land within one question of FAISS, on the free tier.
- **The gap is retrieval quality,** not the answer model.

## Architecture

```mermaid
flowchart LR
    A["Four 10-K filings"]:::data --> B["Chunk and embed<br>2 chunkers x 2 embedders"]:::train
    B --> C["FAISS or<br>Azure AI Search"]:::azure
    C --> D["Top-8 chunks"]:::train
    A --> E["PageIndex<br>table-of-contents tree"]:::train
    E --> F["LLM navigates<br>the tree"]:::train
    D --> G["Answer model<br>one of two"]:::train
    F --> G
    G --> H["LLM judge<br>correct, faithful"]:::score
    H --> I["results/comparison.md"]:::score
    classDef data fill:#e8f1fd,stroke:#257de0,color:#0b1020
    classDef train fill:#fff1e8,stroke:#f47230,color:#0b1020
    classDef azure fill:#0078d4,stroke:#004e8c,color:#ffffff
    classDef score fill:#e9f8ef,stroke:#2ea043,color:#0b1020
```

<p align="center"><em>Vector RAG and vectorless PageIndex answer the same 54 questions and are judged the same way.</em></p>

## Contents

- [Architecture](#architecture)
- [Headline](#headline)
- [Azure AI Search rerun](#azure-ai-search-rerun)
- [Layout](#layout)
- [Reproducing](#reproducing)
- [Related](#related)
- [Notes](#notes)
- [Citation](#citation)
- [Licence](#licence)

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

## Citation

If this work is useful to you, please cite the repository:

```bibtex
@misc{saikia2026_rag_bake_off,
  author       = {Bhaskar Saikia},
  title        = {RAG bake-off on real 10-K filings},
  year         = {2026},
  howpublished = {\url{https://github.com/th3jarvis/rag-bake-off}}
}
```

## Licence

Our code is released under the [MIT License](LICENSE). Bundled third-party material keeps its own terms:

- `pageindex/`: [PageIndex](https://github.com/VectifyAI/PageIndex) by Vectify AI, [MIT License](pageindex/LICENSE).
- `data/financebench/questions.jsonl`, and the FinanceBench questions and answers repeated in `src/`, `post/` and `results/`: [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) by Patronus AI, CC BY-NC 4.0 (non-commercial use only).
- The company filings in `data/` belong to their respective companies.
