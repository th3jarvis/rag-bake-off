"""Baseline RAG: pypdf -> token chunks -> embedding -> FAISS top-k."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import tiktoken
from pypdf import PdfReader

from src.common import (
    ANSWER_PROMPT, CONFIGS, Config, RESULTS, Usage, chat, embed, timed,
)


def index_path(name: str = "apple", config: str = "small") -> Path:
    return RESULTS / f"baseline_{name}_{config}.faiss"


def chunks_path(name: str = "apple", config: str = "small") -> Path:
    return RESULTS / f"baseline_chunks_{name}_{config}.jsonl"


_enc = tiktoken.get_encoding("cl100k_base")


def _extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    return [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]


def _chunk_pages_fixed(pages, size: int, overlap: int) -> list[dict]:
    """Plain token-window chunking (the naive baseline)."""
    full_tokens, page_index = [], []
    for page_num, text in pages:
        toks = _enc.encode(text)
        full_tokens.extend(toks)
        page_index.extend([page_num] * len(toks))

    chunks = []
    step = size - overlap
    for start in range(0, len(full_tokens), step):
        end = min(start + size, len(full_tokens))
        if end - start < 50:
            break
        toks = full_tokens[start:end]
        chunks.append({
            "id": len(chunks),
            "text": _enc.decode(toks),
            "page_start": page_index[start],
            "page_end": page_index[end - 1],
        })
        if end == len(full_tokens):
            break
    return chunks


def _chunk_pages_recursive(pages, size: int, overlap: int) -> list[dict]:
    """Recursive separator splitting: try paragraph -> line -> sentence -> word.
    Honours natural boundaries; produces cleaner chunks than fixed token windows."""
    separators = ["\n\n", "\n", ". ", " "]

    # First produce a sequence of (page_num, text) where text is split at the
    # broadest separator that keeps pieces under `size` tokens.
    def split_recursive(text: str, depth: int = 0) -> list[str]:
        if len(_enc.encode(text)) <= size:
            return [text] if text.strip() else []
        sep = separators[min(depth, len(separators) - 1)]
        parts = text.split(sep)
        if len(parts) == 1 and depth + 1 < len(separators):
            return split_recursive(text, depth + 1)
        out = []
        buf = ""
        for part in parts:
            candidate = (buf + sep + part) if buf else part
            if len(_enc.encode(candidate)) <= size:
                buf = candidate
            else:
                if buf:
                    if len(_enc.encode(buf)) > size:
                        out.extend(split_recursive(buf, depth + 1))
                    else:
                        out.append(buf)
                buf = part
        if buf:
            if len(_enc.encode(buf)) > size:
                out.extend(split_recursive(buf, depth + 1))
            else:
                out.append(buf)
        return [c for c in out if c.strip()]

    raw_pieces = []  # (page_num, text)
    for page_num, page_text in pages:
        for piece in split_recursive(page_text):
            raw_pieces.append((page_num, piece))

    # Add overlap by prefixing each piece with the tail of the previous one.
    chunks = []
    prev_tail = ""
    prev_page = None
    for page_num, text in raw_pieces:
        text_with_overlap = (prev_tail + " " + text).strip() if prev_tail else text
        toks = _enc.encode(text_with_overlap)
        if len(toks) > size:
            text_with_overlap = _enc.decode(toks[:size])
        chunks.append({
            "id": len(chunks),
            "text": text_with_overlap,
            "page_start": prev_page if prev_tail else page_num,
            "page_end": page_num,
        })
        # Tail = last `overlap` tokens of this chunk
        tail_toks = _enc.encode(text_with_overlap)[-overlap:] if overlap else []
        prev_tail = _enc.decode(tail_toks)
        prev_page = page_num
    return chunks


def _chunk_pages(pages, cfg: Config) -> list[dict]:
    if cfg.chunk_strategy == "recursive":
        return _chunk_pages_recursive(pages, cfg.chunk_size, cfg.chunk_overlap)
    return _chunk_pages_fixed(pages, cfg.chunk_size, cfg.chunk_overlap)


def build_index(pdf_path: Path, name: str = "apple", config: str = "small",
                usage: Usage | None = None) -> tuple[faiss.Index, list[dict]]:
    cfg: Config = CONFIGS[config]
    usage = usage or Usage()
    pages = _extract_pages(pdf_path)
    chunks = _chunk_pages(pages, cfg)

    BATCH = 96
    vectors = []
    for i in range(0, len(chunks), BATCH):
        batch = [c["text"] for c in chunks[i:i + BATCH]]
        vectors.extend(embed(batch, usage, model=cfg.embed_model))
    arr = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(arr)

    index = faiss.IndexFlatIP(arr.shape[1])
    index.add(arr)

    ip = index_path(name, config)
    cp = chunks_path(name, config)
    ip.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(ip))
    with cp.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    return index, chunks


def load_index(name: str = "apple", config: str = "small") -> tuple[faiss.Index, list[dict]]:
    index = faiss.read_index(str(index_path(name, config)))
    chunks = [json.loads(l) for l in chunks_path(name, config).open()]
    return index, chunks


def retrieve(question: str, index, chunks, usage: Usage, cfg: Config,
             k: int | None = None) -> tuple[str, list[int]]:
    k = k if k is not None else cfg.top_k
    qvec = np.asarray(embed([question], usage, model=cfg.embed_model), dtype="float32")
    faiss.normalize_L2(qvec)
    _, ids = index.search(qvec, k)
    picked = [chunks[i] for i in ids[0]]
    context = "\n\n".join(
        f"[chunk {c['id']} | pages {c['page_start']}-{c['page_end']}]\n{c['text']}"
        for c in picked
    )
    return context, [c["id"] for c in picked]


def query(question: str, index, chunks, config: str = "small") -> dict:
    cfg = CONFIGS[config]
    usage = Usage()
    with timed() as elapsed:
        context, ids = retrieve(question, index, chunks, usage, cfg)
        answer = chat(
            cfg.answer_model,
            [{"role": "user", "content": ANSWER_PROMPT.format(
                question=question, context=context)}],
            usage,
            temperature=0,
        )
        ms = elapsed()
    return {
        "pipeline": "baseline",
        "config": config,
        "question": question,
        "answer": answer,
        "retrieved": ids,
        "context_chars": len(context),
        "latency_ms": ms,
        "usage": usage.to_dict(),
    }
