"""Shared infrastructure: OpenAI client, prompts, cost/usage tracking, timing,
and the (small | large) config selector that all scripts respect.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI

# The key comes from the environment. Locally it is injected from 1Password:
#   op run --env-file=config/secrets.op -- uv run python scripts/02_run_eval.py
if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Run commands through "
                     "'op run --env-file=config/secrets.op --' or export the key.")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PDF_PATH = DATA / "apple-10k.pdf"


@dataclass(frozen=True)
class Config:
    name: str
    build_model: str         # PageIndex tree builder
    retrieve_model: str      # PageIndex node-selection LLM
    answer_model: str        # both pipelines' answer generator
    embed_model: str         # baseline embedding model
    chunk_strategy: str = "fixed"  # "fixed" or "recursive"
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 5


CONFIGS = {
    # ── Legacy combos (kept; data already on disk) ──────────────────────────
    # `small` carries both PageIndex 5.4-mini AND baseline naive · mini + emb-small.
    "small": Config(
        name="small",
        build_model="gpt-5.4-mini",
        retrieve_model="gpt-5.4-mini",
        answer_model="gpt-5.4-mini",
        embed_model="text-embedding-3-small",
    ),
    # `large` carries both PageIndex 5.4 AND baseline naive · full + emb-large.
    "large": Config(
        name="large",
        build_model="gpt-5.4",
        retrieve_model="gpt-5.4",
        answer_model="gpt-5.4",
        embed_model="text-embedding-3-large",
    ),
    # `tuned` is baseline-only: tuned · mini + emb-large.
    "tuned": Config(
        name="tuned",
        build_model="gpt-5.4-mini",
        retrieve_model="gpt-5.4-mini",
        answer_model="gpt-5.4-mini",
        embed_model="text-embedding-3-large",
        chunk_strategy="recursive",
        chunk_size=500,
        chunk_overlap=50,
        top_k=8,
    ),
    # ── New baseline-only combos to fill the 2×2×2 matrix ───────────────────
    # Naive (fixed 800/100, top-5):
    "bn_ml": Config(  # mini + emb-large
        name="bn_ml",
        build_model="gpt-5.4-mini", retrieve_model="gpt-5.4-mini",
        answer_model="gpt-5.4-mini", embed_model="text-embedding-3-large",
    ),
    "bn_fs": Config(  # full + emb-small
        name="bn_fs",
        build_model="gpt-5.4", retrieve_model="gpt-5.4",
        answer_model="gpt-5.4", embed_model="text-embedding-3-small",
    ),
    # Tuned (recursive 500/50, top-8):
    "bt_ms": Config(  # mini + emb-small
        name="bt_ms",
        build_model="gpt-5.4-mini", retrieve_model="gpt-5.4-mini",
        answer_model="gpt-5.4-mini", embed_model="text-embedding-3-small",
        chunk_strategy="recursive", chunk_size=500, chunk_overlap=50, top_k=8,
    ),
    "bt_fs": Config(  # full + emb-small
        name="bt_fs",
        build_model="gpt-5.4", retrieve_model="gpt-5.4",
        answer_model="gpt-5.4", embed_model="text-embedding-3-small",
        chunk_strategy="recursive", chunk_size=500, chunk_overlap=50, top_k=8,
    ),
    "bt_fl": Config(  # full + emb-large
        name="bt_fl",
        build_model="gpt-5.4", retrieve_model="gpt-5.4",
        answer_model="gpt-5.4", embed_model="text-embedding-3-large",
        chunk_strategy="recursive", chunk_size=500, chunk_overlap=50, top_k=8,
    ),
}

# Configs for which PageIndex should be built/run. Everything else is baseline-only.
PAGEINDEX_CONFIGS = {"small", "large"}

# Judge stays on a fixed cheap model so it doesn't bias either side.
JUDGE_MODEL = "gpt-5.4-mini"

# USD per 1M tokens (input, output). Embedding models put cost on the input column.
# Prices verified May 2026 from OpenAI's published pricing.
PRICE_PER_M_TOK = {
    "gpt-5.4":         (2.50, 15.00),
    "gpt-5.4-mini":    (0.75,  4.50),
    "gpt-4o-2024-11-20": (2.50, 10.00),
    "gpt-4o-mini":     (0.15,  0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}

client = OpenAI()

ANSWER_PROMPT = """You are a careful financial-document QA assistant.
Answer the question using ONLY the provided context. If the answer is not
present in the context, reply exactly: Not in document.

Be concise. When the answer is a number, include the unit and the period
(e.g. "$201,183 million for FY2024"). When citing, mention the section name.

Question: {question}

Context:
{context}

Answer:"""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embed_tokens: int = 0
    by_model: dict = field(default_factory=dict)

    def add(self, model: str, prompt: int = 0, completion: int = 0, embed: int = 0):
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.embed_tokens += embed
        slot = self.by_model.setdefault(model, {"prompt": 0, "completion": 0, "embed": 0})
        slot["prompt"] += prompt
        slot["completion"] += completion
        slot["embed"] += embed

    def cost_usd(self) -> float:
        total = 0.0
        for model, t in self.by_model.items():
            in_price, out_price = PRICE_PER_M_TOK.get(model, (0.0, 0.0))
            total += (t["prompt"] + t["embed"]) / 1_000_000 * in_price
            total += t["completion"] / 1_000_000 * out_price
        return total

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "embed_tokens": self.embed_tokens,
            "cost_usd": round(self.cost_usd(), 5),
            "by_model": self.by_model,
        }


@contextmanager
def timed():
    t0 = time.perf_counter()
    yield lambda: int((time.perf_counter() - t0) * 1000)


def chat(model: str, messages: list[dict], usage: Usage, **kwargs) -> str:
    resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
    u = resp.usage
    usage.add(model, prompt=u.prompt_tokens, completion=u.completion_tokens)
    return resp.choices[0].message.content


def embed(texts: list[str], usage: Usage, model: str) -> list[list[float]]:
    resp = client.embeddings.create(model=model, input=texts)
    usage.add(model, embed=resp.usage.total_tokens)
    return [d.embedding for d in resp.data]
