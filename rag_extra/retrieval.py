"""Поиск для V2 (hybrid) и V3 (parent–child) на общем корпусе rag_v1."""

import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from rag_v1.answer import get_index
from rag_v1.corpus import DATA, read_jsonl
from rag_v1.query import embedding_query

_TOKEN = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
RRF_K = 60
CANDIDATES = 30


def tokens(text):
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=1)
def bm25_index():
    return BM25Okapi([tokens(chunk["text"]) for chunk in get_index().chunks])


@lru_cache(maxsize=1)
def page_texts():
    return {(page["doc_id"], page["pdf_page"]): page for page in read_jsonl(DATA / "pages.jsonl")}


def unique_pages(hits, top_k):
    seen, pages = set(), []
    for hit in hits:
        key = (hit["doc_id"], hit["pdf_page"])
        if key in seen:
            continue
        seen.add(key)
        pages.append(hit)
        if len(pages) == top_k:
            break
    return pages


def hybrid_candidates(question, count=CANDIDATES):
    """Reciprocal Rank Fusion выдачи BM25 и dense-поиска по фрагментам."""
    index = get_index()
    query = embedding_query(question)
    dense = index.search(
        query, top_k=count, unique_pages=False, use_metadata=False, translate_query=False
    )
    scores = bm25_index().get_scores(tokens(query))
    order = np.argsort(-scores, kind="stable")[:count]
    rrf, by_id = {}, {}
    for rank, hit in enumerate(dense, start=1):
        rrf[hit["chunk_id"]] = rrf.get(hit["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
        by_id[hit["chunk_id"]] = hit
    for rank, row in enumerate(order, start=1):
        if scores[row] <= 0:
            break
        chunk = index.chunks[row]
        rrf[chunk["chunk_id"]] = rrf.get(chunk["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
        by_id.setdefault(chunk["chunk_id"], {**chunk, "score": float(scores[row])})
    ranked = sorted(by_id.values(), key=lambda hit: rrf[hit["chunk_id"]], reverse=True)
    for hit in ranked:
        hit["score"] = rrf[hit["chunk_id"]]
    return ranked


def hybrid_search(question, top_k=5):
    return unique_pages(hybrid_candidates(question), top_k)


def parent_child_search(question, top_k=5, child_k=10):
    """Поиск по коротким фрагментам, в контекст уходит родительская страница целиком."""
    children = get_index().search(question, top_k=child_k, unique_pages=False)
    parents = page_texts()
    return [
        {**parents[(child["doc_id"], child["pdf_page"])], "score": child["score"]}
        for child in unique_pages(children, top_k)
    ]