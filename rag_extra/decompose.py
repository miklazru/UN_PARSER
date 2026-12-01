"""V5: декомпозиция сложного вопроса на подвопросы, поиск по каждому, единый ответ."""

import json
import re

from rag_v1.ollama import chat
from rag_v1.query import embedding_query
from .retrieval import hybrid_search

MAX_SUBQUERIES = 3
PAGES_PER_SUBQUERY = 3
PROMPT = """You split questions about UN procurement rules into independent English search queries.
Return at most 3 queries. Each query must be self-contained: keep organization names,
revision numbers, section numbers and acronyms from the question. If the question is simple,
return a single query equivalent to the question. Do not answer the question."""
FORMAT = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
}
_JSON_FENCE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.I | re.S)


def subqueries(question, llm=None):
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        if llm is None:
            content = chat(messages, options={"num_predict": 200}, response_format=FORMAT, timeout=60)
        else:
            messages[0]["content"] += '\nReturn only one JSON object: {"queries": ["...", "..."]}.'
            content = llm.complete(messages)
        fenced = _JSON_FENCE.fullmatch(content.strip())
        if fenced:
            content = fenced.group(1)
        queries = json.loads(content)["queries"]
        queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()][:MAX_SUBQUERIES]
        if queries:
            return queries
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return [embedding_query(question)]


def decomposed_search(question, top_k=5, llm=None):
    lists = [hybrid_search(q, top_k=PAGES_PER_SUBQUERY) for q in subqueries(question, llm=llm)]
    merged, seen = [], set()
    for rank in range(PAGES_PER_SUBQUERY):
        for hits in lists:
            if rank >= len(hits):
                continue
            hit = hits[rank]
            key = (hit["doc_id"], hit["pdf_page"])
            if key not in seen:
                seen.add(key)
                merged.append(hit)
    return merged[:top_k]