import logging
import re
from functools import lru_cache

from .ollama import chat

_LOG = logging.getLogger(__name__)
_RUSSIAN = re.compile(r"[а-яё]", re.IGNORECASE)
_TRANSLATION_PROMPT = (
    "Translate this Russian procurement search query into natural English. "
    "Preserve organization names, revision numbers, acronyms, and section numbers. "
    "Return only the English query. Do not answer, add facts, or guess a section title."
)


@lru_cache(maxsize=256)
def translate(question):
    translation = chat(
        [
            {"role": "system", "content": _TRANSLATION_PROMPT},
            {"role": "user", "content": question},
        ],
        options={"num_predict": 120},
        timeout=45,
    )
    if not translation:
        raise ValueError("Ollama вернула пустой перевод")
    return translation


def embedding_query(question):
    if _RUSSIAN.search(question) is None:
        return question
    try:
        return translate(question)
    except (OSError, RuntimeError, ValueError):
        _LOG.warning("Перевод недоступен. Поиск использует исходный запрос.")
        return question
