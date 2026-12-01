from rag_extra import SYSTEMS as EXTRA_SYSTEMS
from rag_extra import answer as extra_answer
from rag_v1.answer import answer as v1_answer

SYSTEMS = {"v1": "V1 · Dense RAG", **EXTRA_SYSTEMS}


def answer(question, system_id="v1", *, llm=None):
    if system_id == "v1":
        return v1_answer(question, system_id, llm=llm)
    if system_id in EXTRA_SYSTEMS:
        return extra_answer(question, system_id, llm=llm)
    raise ValueError(f"Неизвестная версия: {system_id!r}")