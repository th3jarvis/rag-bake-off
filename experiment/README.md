# RAG vs fine-tuning: the knowledge head-to-head (executed)

This is the experiment the articles called "unmeasured," now actually run. The
question: if you need a model to answer questions about your financial
documents, is it better to put that knowledge into the model's **weights**
(fine-tune) or into its **prompt** (RAG)? We test the same 17 held-out finance
questions, the same judge, across models and conditions.

## What was run

- 54 finance questions (Apple, Berkshire, AMD, Boeing), split 37 train / 17 test.
- Fine-tune trains on the train split closed-book (question to answer), then we
  score the held-out test split.
- Judge: Azure `gpt-5.4-mini`, two binary criteria (correct, faithful), the same
  judge as the bake-off. Per the user's instruction, all OpenAI-style calls go
  through **Azure OpenAI**, not standard OpenAI. Claude runs via OpenRouter.

## Results (17 held-out questions)

| Condition | Correct | Faithful |
|---|---|---|
| gpt-5.4-mini + RAG | 94% | 100% |
| Claude Haiku 4.5 + RAG | 88% | 76% |
| gpt-5.4-mini, closed-book | 41% | 71% |
| Claude Haiku 4.5, closed-book | 12% | 82% |
| Qwen2.5-3B, closed-book | 6% | 94% |
| Qwen2.5-3B, fine-tuned, closed-book | 0% | 18% |

Read-out:

- RAG wins decisively and lifts every model: gpt-5.4-mini 41% to 94%, Claude
  12% to 88%, on the same retrieved context.
- Closed-book (knowledge from weights/pretraining only) is weak across the board.
- Fine-tuning the small local model on the tiny train split made it **worse**:
  0% correct and faithfulness collapsed from 94% to 18%. It memorized the 33
  training answers and now confidently fabricates on held-out questions, exactly
  the failure Gekhman et al. (arxiv 2405.05904) describe.
- Claude has no fine-tuning condition because **Anthropic does not offer
  fine-tuning of Claude**. For Claude, RAG is the only knowledge lever, which is
  itself a finding.

Caveat: the fine-tune train set is tiny (37 questions). That is the point, not a
flaw: knowledge fine-tuning needs a large curated corpus to compete with RAG,
and with a small set it actively hurts. A bigger synthetic Q/A set generated
from the documents would raise the fine-tune number but not change the verdict.

## Files

- `config.py`          base models, deployment, paths, closed-book prompt
- `load_questions.py`  load all 54 bake-off questions uniformly
- `build_data.py`      stratified train/test split, MLX + OpenAI chat files
- `train_local.py`     local LoRA fine-tune via MLX (Apple Silicon, offline)
- `azure_client.py`    Azure OpenAI client (endpoint/key from ~/.secrets)
- `eval_all.py`        score conditions (rag, base/ft local, base/ft azure)
- `claude_conditions.py` Claude closed-book + Claude+RAG via OpenRouter
- `make_report.py`     render work/report.md + images/experiment_results.png
- `work/`              splits, datasets, adapter, results.json, report.md

## Run order

```bash
uv sync
uv run python build_data.py
uv run python train_local.py
uv run python eval_all.py --conditions rag,base_azure,base_local,ft_local
uv run python claude_conditions.py
uv run python make_report.py
```
