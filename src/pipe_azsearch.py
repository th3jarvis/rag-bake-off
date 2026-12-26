"""Azure AI Search retrieval over the tuned baseline's chunks.

Three modes, everything else held constant (chunks, embedding model, top-k,
answer model, prompt, judge):
  vector    pure vector search (HNSW, cosine)
  hybrid    BM25 keyword search plus vector search, fused with RRF
  semantic  hybrid, then reranked by the Azure AI Search semantic ranker
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery

from src.common import ANSWER_PROMPT, CONFIGS, ROOT, Usage, chat, embed, timed
from src.pipe_baseline import chunks_path

SETTINGS = yaml.safe_load((ROOT / "config" / "azure_search.yaml").read_text())
EMBED_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}


def _credential() -> AzureKeyCredential:
    return AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"])


def search_client() -> SearchClient:
    return SearchClient(SETTINGS["endpoint"], SETTINGS["index"], _credential())


def create_index() -> None:
    cfg = CONFIGS[SETTINGS["chunk_config"]]
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="doc", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="chunk_id", type=SearchFieldDataType.Int32),
        SimpleField(name="page_start", type=SearchFieldDataType.Int32),
        SimpleField(name="page_end", type=SearchFieldDataType.Int32),
        SearchableField(name="content", type=SearchFieldDataType.String,
                        analyzer_name="en.microsoft"),
        SearchField(
            name="embedding",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True, stored=False,
            vector_search_dimensions=EMBED_DIMS[cfg.embed_model],
            vector_search_profile_name="hnsw",
        ),
    ]
    index = SearchIndex(
        name=SETTINGS["index"],
        fields=fields,
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw-algo")],
            profiles=[VectorSearchProfile(name="hnsw",
                                          algorithm_configuration_name="hnsw-algo")],
        ),
        semantic_search=SemanticSearch(configurations=[SemanticConfiguration(
            name=SETTINGS["semantic_config"],
            prioritized_fields=SemanticPrioritizedFields(
                content_fields=[SemanticField(field_name="content")]),
        )]),
    )
    SearchIndexClient(SETTINGS["endpoint"], _credential()).create_or_update_index(index)


def upload_doc(doc: str, usage: Usage) -> int:
    cfg = CONFIGS[SETTINGS["chunk_config"]]
    chunks = [json.loads(l) for l in chunks_path(doc, SETTINGS["chunk_config"]).open()]
    client = search_client()
    batch_size = 96
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vectors = embed([c["text"] for c in batch], usage, model=cfg.embed_model)
        client.upload_documents([{
            "id": f"{doc}-{c['id']}",
            "doc": doc,
            "chunk_id": c["id"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "content": c["text"],
            "embedding": v,
        } for c, v in zip(batch, vectors)])
    return len(chunks)


def retrieve(question: str, doc: str, mode: str, usage: Usage) -> tuple[str, list[int]]:
    cfg = CONFIGS[SETTINGS["chunk_config"]]
    top_k = SETTINGS["top_k"]
    qvec = embed([question], usage, model=cfg.embed_model)[0]
    kwargs = {
        "filter": f"doc eq '{doc}'",
        "top": top_k,
        "select": ["chunk_id", "page_start", "page_end", "content"],
    }
    if mode == "vector":
        kwargs["search_text"] = None
        kwargs["vector_queries"] = [VectorizedQuery(
            vector=qvec, k_nearest_neighbors=top_k, fields="embedding")]
    else:
        kwargs["search_text"] = question
        kwargs["vector_queries"] = [VectorizedQuery(
            vector=qvec, k_nearest_neighbors=SETTINGS["candidates"], fields="embedding")]
        if mode == "semantic":
            kwargs["query_type"] = "semantic"
            kwargs["semantic_configuration_name"] = SETTINGS["semantic_config"]
    picked = list(search_client().search(**kwargs))[:top_k]
    context = "\n\n".join(
        f"[chunk {c['chunk_id']} | pages {c['page_start']}-{c['page_end']}]\n{c['content']}"
        for c in picked
    )
    return context, [c["chunk_id"] for c in picked]


def query(question: str, doc: str, mode: str) -> dict:
    cfg = CONFIGS[SETTINGS["chunk_config"]]
    usage = Usage()
    with timed() as elapsed:
        context, ids = retrieve(question, doc, mode, usage)
        answer = chat(
            cfg.answer_model,
            [{"role": "user", "content": ANSWER_PROMPT.format(
                question=question, context=context)}],
            usage,
            temperature=0,
        )
        ms = elapsed()
    return {
        "pipeline": f"azs_{mode}",
        "config": SETTINGS["chunk_config"],
        "question": question,
        "answer": answer,
        "retrieved": ids,
        "context_chars": len(context),
        "latency_ms": ms,
        "usage": usage.to_dict(),
    }
