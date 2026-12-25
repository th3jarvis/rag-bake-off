![Animated intro](./rag_bakeoff_intro.gif)

# I asked ten RAG pipelines the same 54 finance questions. Here's where each one broke.

*A bake-off between PageIndex (a vectorless, LLM-navigated TOC tree) and eight flavours of standard chunk-and-embed RAG. Apple FY2024, Berkshire Hathaway 2024, plus AMD and Boeing from FinanceBench. With diagrams, code, and the questions where each one breaks.*

---

## A confession to start with

I asked my baseline RAG, "How does the 10-K describe Apple Intelligence?"

It answered, with confidence: *"Not in document."*

I'd already upgraded to GPT-5.4 and `text-embedding-3-large` - the better, pricier embeddings. The exact phrase, "Apple Intelligence™, a personal intelligence system that uses generative models", sits on page 24. The baseline never put that page in its top-5 cosine matches, because the question's words don't textually rhyme with a bullet point in a list of quarterly announcements.

The same naive baseline took a real $1.2 billion hurricane loss at Berkshire and reported it as the wrong event. It also gave "$318 billion" for US Treasury Bills, when that figure is cash and Treasury Bills combined (the actual number is $286 billion). It also got nearly every multi-section question on AMD wrong - every one in a row.

That's the story I want to tell here. Vector search works astonishingly well, except for the bits where it doesn't, and "the bits where it doesn't" tend to be the bits where you most need the answer to be right.

I tested **ten pipelines** on four real, freely-downloadable finance documents. Two of them came from my own hand-written eval; two came from FinanceBench, the published benchmark from Patronus AI ([arxiv 2311.11944](https://arxiv.org/abs/2311.11944)). 54 questions per pipeline. Here's what I found.

---

## The contestants - a 2 × 2 × 2 baseline matrix plus PageIndex

I wanted to be honest about *which* axis of the baseline mattered. So instead of "naive vs tuned vs PageIndex", I ran every cell of a **2 × 2 × 2 baseline matrix**:

• **Chunking**: *Naive* (fixed 800-token chunks, top-5) vs *Tuned* (recursive 500-token chunks, top-8)

• **Answer model**: `gpt-5.4-mini` vs `gpt-5.4`

• **Embedding model**: `text-embedding-3-small` vs `text-embedding-3-large`

That's eight baseline configurations — every cell of the matrix runs. Plus PageIndex with both `gpt-5.4-mini` and `gpt-5.4` doing the tree-build and navigation. **Ten pipelines total.**

### Baseline RAG - what most of us reach for first

![Baseline RAG architecture](./images/02_baseline_pipeline.png)

You know this one. Take the PDF, extract the text, slice it into chunks, embed each chunk into a high-dimensional vector, dump the vectors into a vector store. At query time, embed the question, do top-K cosine, stuff the top chunks into the prompt, generate the answer.

The whole pipeline assumes that *text similarity in embedding space ≈ semantic relevance*. Most of the time, it does.

I varied three things:

• **Chunking strategy.** *Naive* uses fixed 800-token chunks with 100-token overlap, top-5. *Tuned* uses recursive separator splitting (paragraphs → lines → sentences → words), 500-token chunks, 50-token overlap, top-8.

• **Answer model.** `gpt-5.4-mini` (cheap) vs `gpt-5.4` (full).

• **Embedding model.** `text-embedding-3-small` ($0.02/M tok) vs `text-embedding-3-large` ($0.13/M tok).

Two × two × two = eight baseline configurations. Same answer prompt across all of them; the only differences live in retrieval.

### PageIndex - vectorless, LLM-navigated

![PageIndex architecture](./images/01_pageindex_pipeline.png)

[PageIndex](https://github.com/VectifyAI/PageIndex) throws the vector store away. Instead it builds a *tree of contents* of the document - every section becomes a node with a title, an LLM-written summary, and the underlying text. At query time you don't embed the question. You hand the LLM the slimmed-down tree (titles plus summaries) and ask it to pick the nodes most likely to contain the answer. A second LLM call generates the answer from those nodes' text.

The pitch: *similarity ≠ relevance*. A human looking up a number in a 100-page filing doesn't fuzzy-match - they navigate the section structure. PageIndex tries to imitate that.

The cost: an LLM call (with the whole tree as context) every time you retrieve. That hurts.

I ran two PageIndex variants:

• **PageIndex · 5.4-mini** - cheap LLM doing both tree-build and navigation.

• **PageIndex · 5.4** - the full-fat model doing both.

---

## The setup

Four real, freely-downloadable finance documents:

![Documents tested](./images/table_documents.png)

For Apple and Berkshire, I wrote 40 questions by hand across three buckets - single-fact lookup, multi-section synthesis, and numeric/table extraction. For AMD and Boeing, I used the open-source FinanceBench questions and answers verbatim.

All ten pipelines use the same answer-generation prompt. Within each cell, the answer model is the same. So any gap that shows up is a *retrieval* gap, not a generation gap.

![Eval flow](./images/03_eval_flow.png)

Scoring is by an LLM judge (`gpt-5.4-mini`) with two binary criteria: `correct` (does the substantive answer agree with ground truth?) and `faithful` (any fabricated facts?). I spot-checked the disagreements by hand; the judge didn't disagree with me.

### A note on the AMD failure mode

AMD's 10-K is the document that pushes PageIndex hardest. The TOC parser hit **3.7% TOC-validation accuracy** with `gpt-5.4-mini` - the cheap-model extraction didn't match the document structure at all. PageIndex's built-in cascade (TOC-with-pages → TOC-no-pages → no-TOC) was supposed to fall back gracefully; in practice, on AMD, the second tier kept dying inside JSON-parse retries before the no-TOC fallback ever ran. With `gpt-5.4`, the cascade completed naturally first time (94 nodes, 100% accuracy, 88s).

I added a tiny safety net in my `build_tree` wrapper that catches the cascade exception and forces the no-TOC path. With that, PageIndex 5.4-mini *also* builds on AMD - 282 nodes, 100% accuracy on the no-TOC pass - and scores 6/7 on the eval. So all 54 questions run on every pipeline.

The pattern still matters, though. If your corpus contains AMD-shaped documents and you're using the cheap model, you'll need that fallback or you'll need to pay for the full one. **TOC parsing has a model-capability floor**, and PageIndex's default cascade can fail noisily before reaching the floor.

---

## The headline

![Heatmap of accuracy across all ten pipelines × four documents](./images/chart_heatmap.png)

Combined across all 54 questions:

![Headline results across all 10 pipelines](./images/table_headline.png)

I have to admit my prior was wrong here. Going in, I expected PageIndex to dominate every benchmark by a wide margin and the baselines to look fragile. The story is more interesting than that.

**The best vectorless system and the best baseline are effectively tied** - 51/54 vs 50/54 - and PageIndex costs **about 70× more**. A one-question gap on 54 questions is too small to call a winner. PageIndex 5.4 also scored lower on faithfulness: 83% against 98%.

**The tuned baseline (5.4-mini + emb-large) is the dark horse.** Recursive splitting + larger embeddings on a *cheap* answer model gets you 93% accuracy and **98% faithfulness** at $0.16 across 54 questions. It's about $0.003 per question - same per-query cost as the worst baseline, fifteen percentage points more accurate.

The naive baseline (5.4-mini + emb-small) was wrong on **twelve of fifty-four questions**. It's the floor. Don't ship it.

---

## The Pareto picture

![Cost vs accuracy - log-scale Pareto frontier](./images/chart_pareto.png)

This is the chart I think you should remember. Cost on a log scale (because it spans nearly three orders of magnitude); accuracy on the y-axis. Anything that isn't on the upper-left frontier is strictly dominated.

The frontier has three points:
• **Tuned · 5.4-mini + emb-small** - the cheapest at 85% / $0.159.

• **Tuned · 5.4-mini + emb-large** - the sweet spot at 93% / $0.163. Cheaper *and* much more accurate than the naive baseline at 78% / $0.18.

• **PageIndex · 5.4** - the ceiling at 94% / $11.05.

Everything else is dominated by one of those three.

In particular: paying for `gpt-5.4` on the answer model - without changing chunking - buys you basically nothing. *Naive 5.4 + emb-large* at 89% / $0.63 is dominated by *tuned 5.4-mini + emb-large* at 93% / $0.16. The expensive answer model isn't where the gap lives; the chunking strategy is.

---

## Where the document matters more than the pipeline

The most interesting axis is the *document* itself.

![Per-document accuracy across all ten pipelines](./images/chart_accuracy_per_doc.png)

![Per-document accuracy across selected pipelines](./images/table_per_doc.png)

Three things to notice:

**Apple is solved.** Almost everything sits at 22-25 out of 25. Apple's 10-K has a clean TOC, a clean cover page, and a writing style that lines up with its section headings. Cosine similarity does fine here - bigger embeddings or a tuned chunker close any remaining gap.

**AMD separates the pipelines hard.** Naive · 5.4-mini + emb-small got **3/7** - and *zero* on multi-section questions. Going from emb-small to emb-large added **two** correct answers (5/7). Going from naive to tuned added another. PageIndex 5.4 hits 7/7; PageIndex 5.4-mini hits 6/7 - but only after I added a no-TOC fallback (without it, the default cascade dies on this document with the cheap model). AMD shows the steepest gradient between worst and best pipeline of any doc here.

**Boeing was hard for everyone.** Six of its seven FinanceBench questions are multi-section synthesis ("Does Boeing have an improving gross margin profile?", "What production-rate changes is Boeing forecasting for FY2023?"). Best score: **5/7** - by *two* baselines. PageIndex 5.4 only got 4/7. PageIndex 5.4-mini got 3/7 - its worst doc. I think Boeing's tree was over-fragmented (281 nodes), and the navigator picked nodes near the right answer but not the right nodes themselves. **No pipeline crossed 71% on Boeing.** This is the pattern people don't talk about: documents where the methodology *itself* doesn't help.

---

## Where each one actually broke

The interesting cases - taken verbatim from the runs.

### Apple Intelligence (Apple, lookup)

> **Q.** How does the 10-K describe Apple Intelligence?
> **Ground truth.** "A personal intelligence system that uses generative models", announced in Q3 of fiscal 2024.

• **Naive · 5.4-mini + emb-small**: *"Not in document."*

• **Naive · 5.4 + emb-large**: *"Not in document."* ← Bigger embeddings + bigger answer model didn't help.

• **Tuned · 5.4-mini + emb-large**: *"Not in document."* My overall favourite missed it too.

• **Tuned + emb-small** (both answer models): got it. With the same chunks, the smaller embedding model found the passage and the larger one didn't.

• **PageIndex** (both): got it. The tree-navigator picked the *Product, Service and Software Announcements* node directly.

The cleanest demonstration that bigger embeddings don't always help.

### Berkshire Treasury Bills (numeric table)

> **Q.** What were Berkshire's short-term investments in US Treasury Bills at 31 Dec 2024 vs 2023?
> **Ground truth.** $286,472M vs $129,619M.

• **Naive · 5.4-mini + emb-small**: answered **"$318.0 billion"** for 2024 and *"Not in document"* for 2023. Both wrong. The $318.0 billion is in the filing, but it is cash and Treasury Bills combined.

• Every pipeline using `text-embedding-3-large`, and both PageIndex variants: got it. Tuned chunking with emb-small still missed it.

A textbook case of a real number used for the wrong thing. That is harder to spot than an invented one, because the figure really is in the document.

### AMD multi-section (where naive collapsed)

The AMD multi-section bucket is where the naive baseline *especially* fell over: 0/4 correct on `naive · 5.4-mini + emb-small`. Tuned 5.4-mini + emb-large got 3/4. Naive 5.4 + emb-large got 4/4 - the one place where a bigger answer model actually mattered. PageIndex 5.4 got 4/4. The cheap embedding + 800-token chunks consistently retrieved adjacent-but-not-relevant passages on questions like "What drove revenue change as of FY22 for AMD?" where the answer is split across the MD&A.

### Boeing multi-section (where everyone lost)

Boeing's FinanceBench questions stretched all the pipelines. "Does Boeing have an improving gross margin profile?" requires aggregating data across the income statement, MD&A, and footnotes - and *no* pipeline handled that synthesis cleanly. PageIndex was over-confident in single-node retrievals; baselines pulled fragments without context. The two best, both at **5/7**: tuned · 5.4-mini + emb-large and naive · 5.4-mini + emb-large.

### Where PageIndex loses on Berkshire

PageIndex 5.4 got all 15 Berkshire questions right, but the judge marked only 12 of the 15 answers as faithful. The other three were correct and added details the judge could not support.

**PageIndex 5.4 never said "Not in document".** It answered all 54 questions, including the three it got wrong. The tuned baseline (5.4-mini + emb-large) abstained on three of its four misses. If you need a system that admits when it doesn't know, that matters.

One caution: the judge compared answers with my reference answers, not with the filing itself. Some details marked unfaithful may be in the document, so longer answers are at a disadvantage.

---

## The cost / latency tax

![Eval-time cost per document - log scale](./images/chart_cost.png)

![Per-query latency](./images/chart_latency.png)

This is the bit where you have to pick your poison:

• **PageIndex · 5.4**: $11.05 to answer 54 questions = about **$0.20 per question**. Eye-watering at scale. 5.5s median latency.

• **PageIndex · 5.4-mini**: $0.044 per question, 87% accuracy across all 54 (with the no-TOC fallback enabled).

• **Tuned · 5.4-mini + emb-large**: **$0.003 per question**, 93% accuracy, 98% faithfulness, 1.1s latency. The chatbot-friendly choice.

• **Naive · 5.4-mini + emb-large**: $0.003 per question, 89% accuracy. So-so.

• **Naive · 5.4-mini + emb-small**: $0.003 per question, 78% accuracy. The floor.

The ratio between the best vectorless pipeline and the best baseline is **70×**. That's a lot of money for one question of accuracy.

---

## When would I actually use each?

After living with these numbers for a couple of days, my heuristics are different from where I started:

**Reach for the tuned baseline (5.4-mini + emb-large) when:**

• This is the default I'd recommend now.

• Recursive splitting + `text-embedding-3-large` + top-8 + a *cheap* answer model is a strict upgrade over naive RAG, at the same per-query cost.

• It hit 93% combined accuracy, 98% faithfulness, and 1.1s latency on this eval.

**Reach for PageIndex · 5.4 when:**

• You need every question attempted, and a person checks the answers.

• You can afford 5+ seconds of latency and ~$0.20 per query.

• The document has a clean TOC the full-fat model can parse. Test it on a sample first.

• You have tested it on your own documents and it clearly beats a tuned baseline.

**Reach for PageIndex · 5.4-mini when:**

• You want PageIndex's navigation properties without the full-fat cost.

• You're running on docs with strong section structure that 5.4-mini can parse (tested it on a sample first; AMD's 10-K broke it).

**Avoid:**

• The naive baseline at 800 tokens with `text-embedding-3-small`. Tuned costs the same and gets fifteen more percentage points.

• Paying for `gpt-5.4` on the answer model without changing chunking. That money is mostly wasted; the gap lives in retrieval.

The **and** option I'd recommend if you can afford it: send the same question to two pipelines (e.g. tuned 5.4-mini + emb-large and PageIndex 5.4) and only return the answer if they agree. On this eval at least one wrong answer would still have got through: both gave nearly the same answer on Boeing's tax rate, and both were marked wrong. Pricey, and it lowers the risk without removing it.

---

## What this isn't

54 questions across four finance documents. Be appropriately sceptical:

• **All finance, all SEC filings.** A scanned legal contract, a poorly-OCR'd medical paper, or a wiki dump would change the story.

• **Two of the four eval sets are mine.** The Apple and Berkshire questions were hand-written. I tried not to bias toward PageIndex's strengths, but the questions are in the open repo if you want to audit. The FinanceBench questions for AMD and Boeing came from an external benchmark - those results aren't biased by my hand.

• **One LLM judge.** Judges drift. I spot-checked the disagreements myself.

• **PageIndex is its own kind of token-hungry.** The whole tree (titles + summaries) goes into the prompt every retrieval call. On a really giant document this becomes a problem on its own.

• **PageIndex's TOC parser depends on the build model.** As AMD demonstrated with 5.4-mini, this isn't free.

• **There are even better baselines I didn't try.** A cross-encoder reranker, hybrid BM25 + vector, or HyDE would each likely close more of the gap. The tuned baseline here is "better-than-out-of-the-box" - not state of the art.

---

## The 54 questions

Every pipeline answered the same set. Apple and Berkshire are mine; AMD and Boeing are FinanceBench. Each is tagged with its bucket - *lookup* (single fact), *multi* (synthesis across sections), *numeric* (number from a table).

### Apple FY2024 10-K - 25 questions

#### Lookup (8)

1\. What was Apple's total net sales for fiscal year 2024?

2\. What was Apple's net income in fiscal year 2024?

3\. Where is Apple's corporate headquarters located?

4\. As of October 18, 2024, how many shareholders of record did Apple report?

5\. What was the size of the new share repurchase program Apple authorized in May 2024?

6\. What is Apple's quarterly cash dividend per share as of fiscal year-end 2024?

7\. How does the 10-K describe Apple Intelligence?

8\. Who has overall responsibility at Apple for managing cybersecurity risks?

#### Multi-section (10)

1\. What major antitrust actions in the U.S. and EU did Apple disclose in fiscal 2024, and what is at stake in each?

2\. How did Greater China and Japan segment net sales perform in 2024 vs 2023, and what drove the difference?

3\. How did R&D and SG&A operating expenses change in 2024 vs 2023, and what drove the changes?

4\. What risks does Apple disclose specifically related to artificial intelligence and machine learning?

5\. What new hardware products did Apple announce in the fourth quarter of fiscal 2024?

6\. What drove the year-over-year growth in Services revenue in fiscal 2024?

7\. Why was Apple's effective tax rate in fiscal 2024 higher than in 2023?

8\. Describe Apple's State Aid Decision tax obligation and how it was funded as of fiscal year-end 2024.

9\. What new accounting standards updates will Apple adopt, and when?

10\. How does Apple measure foreign exchange risk on its derivative positions, and what is the disclosed maximum one-day loss?

#### Numeric / table (7)

1\. What were iPhone net sales in fiscal 2024, and how did they compare to fiscal 2023?

2\. What were Services net sales in fiscal 2024 and fiscal 2023?

3\. What was Apple's total cost of sales in fiscal 2024 vs fiscal 2023?

4\. What was the Products gross margin percentage for fiscal years 2024, 2023, and 2022?

5\. What was Apple's diluted earnings per share in fiscal 2024 and fiscal 2023?

6\. What was cash generated by operating activities in fiscal 2024?

7\. What were Apple's total assets as of September 28, 2024?

### Berkshire Hathaway 2024 Annual Report - 15 questions

#### Lookup (5)

1\. Who are Berkshire Hathaway's named executive officers per the 2024 10-K, and what is each one's role?

2\. When did Berkshire last declare a cash dividend?

3\. What is the minimum cash and Treasury holdings threshold below which Berkshire will not repurchase its common stock?

4\. What were Berkshire Hathaway's total revenues for the year ended December 31, 2024?

5\. What was the year-end 2024 aggregate market value of Berkshire's five Japanese trading-company investments, and what was the cost basis?

#### Multi-section (6)

1\. What insurance subsidiaries make up Berkshire's underwriting business, and what is the long-term underwriting goal?

2\. How did GEICO's underwriting earnings change in 2024 vs 2023, and what were the main drivers?

3\. What significant catastrophe events affected Berkshire's 2024 insurance results, and what subsequent event is disclosed?

4\. How does Berkshire govern cybersecurity risk at both the holding-company and subsidiary level?

5\. What does the 2024 chairman's letter disclose about the five Japanese trading-company investments and the matched yen-denominated borrowings?

6\. What regulatory and coal-revenue exposures does Berkshire disclose for BNSF?

#### Numeric / table (4)

1\. What were GEICO's pre-tax underwriting earnings in 2024?

2\. What were Berkshire Hathaway's total assets as of December 31, 2024?

3\. What was net earnings attributable to Berkshire shareholders in 2024 (and how did it compare with 2023)?

4\. What were Berkshire's short-term investments in U.S. Treasury Bills at December 31, 2024 vs December 31, 2023?

### AMD FY2022 10-K - 7 questions (FinanceBench)

1\. *(lookup)* What are the major products and services that AMD sells as of FY22?

2\. *(lookup)* What drove revenue change as of the FY22 for AMD?

3\. *(multi)* Does AMD have a reasonably healthy liquidity profile based on its quick ratio for FY22? If the quick ratio is not relevant to measure liquidity, please state that and explain why.

4\. *(multi)* What drove operating margin change as of the FY22 for AMD? If operating margin is not a useful metric for a company like this, then please state that and explain why.

5\. *(multi)* From FY21 to FY22, excluding Embedded, in which AMD reporting segment did sales proportionally increase the most?

6\. *(multi)* Did AMD report customer concentration in FY22?

7\. *(numeric)* Among operations, investing, and financing activities, which brought in the most (or lost the least) cash flow for AMD in FY22?

### Boeing FY2022 10-K - 7 questions (FinanceBench)

1\. *(lookup)* Has Boeing reported any materially important ongoing legal battles from FY2022?

2\. *(multi)* Are there any product categories / service categories that represent more than 20% of Boeing's revenue for FY2022?

3\. *(multi)* Does Boeing have an improving gross margin profile as of FY2022? If gross margin is not a useful metric for a company like this, then state that and explain why.

4\. *(multi)* Who are the primary customers of Boeing as of FY2022?

5\. *(multi)* Is Boeing's business subject to cyclicality?

6\. *(multi)* What production rate changes is Boeing forecasting for FY2023?

7\. *(multi)* How does Boeing's effective tax rate in FY2022 compare to FY2021?

### The shared answer prompt

Identical for all ten pipelines:

```python
ANSWER_PROMPT = """You are a careful financial-document QA assistant.
Answer the question using ONLY the provided context. If the answer is not
present in the context, reply exactly: Not in document.

Be concise. When the answer is a number, include the unit and the period.
When citing, mention the section name.

Question: {question}
Context: {context}
Answer:"""
```

The "say *Not in document*" instruction matters more than I'd realised. Without it both pipelines hallucinate noticeably more. The tuned baseline respects the instruction reliably (98% faithfulness); the naive one still gave eight answers the judge marked unfaithful.

---

## The takeaway

If you only remember one thing: **a well-tuned baseline RAG matches vectorless retrieval on this test at 1/70th the cost.** Recursive separator splitting, smaller chunks, larger top-K, and the bigger embedding model close almost all of the accuracy gap, at the *same* per-query cost as the naive baseline.

Where vectorless retrieval still wins, narrowly:

1. **Finding passages that embeddings miss.** Both PageIndex variants found the Apple Intelligence passage. Six of the eight baselines did not.
2. **Documents with strong, parseable structure** - long 10-Ks, contracts, policy docs.

Where vectorless retrieval struggles:

1. **Cheap models can't always parse the TOC.** On AMD, 5.4-mini could not build the tree until I added a fallback, and then scored 6/7. With 5.4 it worked first time and scored 7/7.
2. **Cost-sensitive deployments.** $0.20 per query may be fine for a low-volume internal tool. It's a non-starter for a high-volume support chatbot.
3. **Tree fragmentation.** Boeing showed PageIndex losing to baselines because its 281-node tree was over-segmented.

So the right question really isn't *"vector or no vector?"* - it's *"how much is one question of accuracy worth, given how this pipeline tends to fail?"*

---

*Code, data and the per-question breakdown live in the repo. More of my work at **[thejarvis.dev](https://thejarvis.dev)**.*

*Updated December 2026: corrected the Apple Intelligence and Treasury Bills examples, the cost frontier, and the conclusions about how PageIndex fails. The scores have not changed.*

*Built and benchmarked on 10 May 2026. `gpt-5.4` and `gpt-5.4-mini` for tree construction, retrieval, generation and judging. `text-embedding-3-small` and `text-embedding-3-large` for the baseline variants. Pricing per OpenAI's published list as of May 2026.*
