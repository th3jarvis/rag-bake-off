"""PageIndex pipeline: tree built once, LLM navigates it for retrieval."""
from __future__ import annotations

import json
from pathlib import Path

from pageindex import page_index_main
from pageindex.utils import ConfigLoader, create_node_mapping, remove_fields

from src.common import (
    ANSWER_PROMPT, CONFIGS, Config, RESULTS, Usage, chat, timed,
)


def tree_path(name: str = "apple", config: str = "small") -> Path:
    return RESULTS / f"pageindex_tree_{name}_{config}.json"


def build_tree(pdf_path: Path, name: str = "apple", config: str = "small") -> dict:
    cfg: Config = CONFIGS[config]
    opt = ConfigLoader().load({
        "model": cfg.build_model,
        "if_add_node_id": "yes",
        "if_add_node_summary": "yes",
        "if_add_node_text": "yes",
        "if_add_doc_description": "no",
    })
    try:
        result = page_index_main(str(pdf_path), opt)
    except Exception as e:
        # PageIndex's TOC-cascade can raise on cheap models for documents
        # with messy TOCs (e.g. AMD's 10-K with gpt-5.4-mini). Force the
        # third-tier `process_no_toc` path by patching check_toc to report
        # "no TOC", which routes tree_parser directly to no-TOC mode.
        print(f"[PageIndex] TOC parse failed ({type(e).__name__}: {e}); "
              f"retrying with forced no-TOC mode")
        from pageindex import page_index as pi_mod
        original_check_toc = pi_mod.check_toc
        pi_mod.check_toc = lambda page_list, opt=None: {
            "toc_content": "", "toc_page_list": [],
            "page_index_given_in_toc": "no",
        }
        try:
            result = page_index_main(str(pdf_path), opt)
        finally:
            pi_mod.check_toc = original_check_toc
    out_path = tree_path(name, config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def load_tree(name: str = "apple", config: str = "small") -> dict:
    return json.loads(tree_path(name, config).read_text())


SEARCH_PROMPT = """You are given a question and the table-of-contents tree of a document.
Each node has node_id, title, and a short summary.
Pick the SMALLEST set of node_ids whose contents are most likely to answer the question.
Prefer 1-3 nodes; never more than 5. Return ONLY the JSON, no prose.

Question: {question}

Tree:
{tree}

Reply format:
{{"thinking": "<one short sentence>", "node_list": ["<node_id>", ...]}}"""


def _slim_tree(tree: dict) -> list:
    return remove_fields(tree["structure"], fields=["text"])


def retrieve(question: str, tree: dict, usage: Usage, cfg: Config) -> tuple[str, list[str]]:
    slim = _slim_tree(tree)
    raw = chat(
        cfg.retrieve_model,
        [{"role": "user", "content": SEARCH_PROMPT.format(
            question=question, tree=json.dumps(slim, ensure_ascii=False))}],
        usage,
        response_format={"type": "json_object"},
        temperature=0,
    )
    parsed = json.loads(raw)
    node_ids = parsed.get("node_list", [])[:5]
    node_map = create_node_mapping(tree["structure"])
    chunks = []
    for nid in node_ids:
        n = node_map.get(nid)
        if not n:
            continue
        text = n.get("text", "")
        if text:
            chunks.append(f"[{nid} | {n.get('title','')}]\n{text}")
    return "\n\n".join(chunks), node_ids


def query(question: str, tree: dict, config: str = "small") -> dict:
    cfg = CONFIGS[config]
    usage = Usage()
    with timed() as elapsed:
        context, node_ids = retrieve(question, tree, usage, cfg)
        answer = chat(
            cfg.answer_model,
            [{"role": "user", "content": ANSWER_PROMPT.format(
                question=question, context=context or "(no context retrieved)")}],
            usage,
            temperature=0,
        )
        ms = elapsed()
    return {
        "pipeline": "pageindex",
        "config": config,
        "question": question,
        "answer": answer,
        "retrieved": node_ids,
        "context_chars": len(context),
        "latency_ms": ms,
        "usage": usage.to_dict(),
    }
