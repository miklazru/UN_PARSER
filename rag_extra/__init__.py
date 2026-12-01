"""RAG V2–V5 на общем корпусе rag_v1 с общей генерацией и бюджетом контекста."""

from rag_v1.answer import generate, page_reference
from .decompose import decomposed_search
from .rerank import reranked_search
from .retrieval import hybrid_search, parent_child_search

SYSTEMS = {
    "v2": "V2 · Hybrid RAG",
    "v3": "V3 · Parent–child RAG",
    "v4": "V4 · Hybrid + reranker",
    "v5": "V5 · Декомпозиция",
}


def answer(question, system_id, *, llm=None, context_pages=5):
    if system_id == "v2":
        ranked = hybrid_search(question, top_k=5)
    elif system_id == "v3":
        ranked = parent_child_search(question, top_k=5)
    elif system_id == "v4":
        ranked = reranked_search(question, top_k=5)
    elif system_id == "v5":
        ranked = decomposed_search(question, top_k=5, llm=llm)
    else:
        raise ValueError(f"Неизвестная версия: {system_id!r}")
    if not 1 <= context_pages <= 5:
        raise ValueError("Поддерживается от одной до пяти страниц контекста")
    result = generate(question, ranked[:context_pages], llm=llm)
    return {**result, "ranked_pages": [page_reference(hit) for hit in ranked]}