import json
import logging
import os
from importlib import import_module
from inspect import signature
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from demo import SCENARIOS, demo_answer
from llm import LLMError, configured_model


APP_DIR = Path(__file__).parent
DEFAULT_SYSTEMS = {
    "v1": "V1 · Dense RAG",
    "v2": "V2 · Hybrid RAG",
    "v3": "V3 · Parent–child RAG",
}
MODEL_MODES = {"ollama": "Локальная Ollama", "api": "Через API", "gigachat": "GigaChat API"}
STYLE = """
<style>
    .block-container { max-width: 62rem; padding-top: 3.5rem; }
    .qa-kicker { color: #355C4C; font-size: .76rem; font-weight: 700;
                 letter-spacing: .13em; text-transform: uppercase; }
    .qa-title { font-family: Georgia, serif; font-weight: 500;
                font-size: clamp(2.4rem, 7vw, 4.65rem); line-height: 1.02;
                letter-spacing: -.045em; margin: .25rem 0 .65rem; padding: 0; }
    .qa-intro { color: #39574A; font-size: 1.12rem; margin-bottom: 1.25rem; }
    [data-testid="stSidebar"] { border-right: 1px solid #DCE0D3; }
    [data-testid="stSidebar"] .stButton button { justify-content: flex-start; }
    [data-testid="stChatMessage"] { border: 1px solid #DFE3D8; }
    [data-testid="stChatMessage"] a { text-underline-offset: .15em; }
    @media (max-width: 640px) { .block-container { padding-top: 2rem; } }
</style>
"""


def source_page(documents, hit):
    doc_id = hit["doc_id"]
    page = hit["pdf_page"]
    document = documents.get(doc_id, {})
    url = document.get("url", "")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or page > document.get("pdf_pages", page):
        return f"Источник `{doc_id}`, страница {page} · ссылка недоступна"
    label = document["title"].replace("[", r"\[").replace("]", r"\]")
    return f"[{label} · стр. {page}](<{parts._replace(fragment=f'page={page}').geturl()}>)"


def clean_pages(items):
    pages = []
    seen = set()
    for item in items:
        doc_id, page = item.get("doc_id"), item.get("pdf_page")
        if not isinstance(doc_id, str) or not doc_id or type(page) is not int or page < 1:
            continue
        if (doc_id, page) not in seen:
            pages.append({"doc_id": doc_id, "pdf_page": page})
            seen.add((doc_id, page))
    return pages


def show_answer(documents, result):
    with st.chat_message("assistant"):
        st.markdown(result["answer"])
        if result["citations"]:
            st.markdown("**Источники**")
            for hit in result["citations"]:
                st.markdown(source_page(documents, hit))
        if result["ranked_pages"]:
            with st.expander("Первые страницы поисковой выдачи"):
                for rank, hit in enumerate(result["ranked_pages"], start=1):
                    st.markdown(f"{rank}. {source_page(documents, hit)}")


def setting(name):
    value = os.getenv(name)
    if value is None:
        try:
            value = st.secrets.get(name, "")
        except FileNotFoundError:
            return ""
    return str(value).strip()


def main():
    st.set_page_config(page_title="Закупки ООН · QA-ассистент", page_icon="📚")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        '<p class="qa-kicker">Секретариат ООН и UNOPS</p>'
        '<h1 class="qa-title">Закупки ООН</h1>'
        '<p class="qa-intro">Вопросы по закупочным процедурам со ссылками на страницы документов.</p>',
        unsafe_allow_html=True,
    )

    documents = json.loads((APP_DIR / "documents.json").read_text(encoding="utf-8"))
    module_name = setting("QA_BACKEND_MODULE")
    systems = DEFAULT_SYSTEMS
    backend = None
    supports_model_switch = False
    if module_name:
        try:
            backend = import_module(module_name)
            systems = getattr(backend, "SYSTEMS", DEFAULT_SYSTEMS)
            documents.update(getattr(backend, "DOCUMENTS", {}))
            supports_model_switch = "llm" in signature(backend.answer).parameters
        except Exception:
            logging.exception("Failed to load QA backend")
            st.error("Не удалось загрузить модуль ассистента. Проверьте конфигурацию сервера.")
            st.stop()
    else:
        st.info("Макет интерфейса. Три примера используют подготовленные ответы.")

    histories = st.session_state.setdefault("histories", {})
    example_question = None
    mode = None
    llm = None
    with st.sidebar:
        system_id = st.selectbox("Версия ассистента", list(systems), format_func=systems.__getitem__)
        if supports_model_switch or backend is None:
            mode = st.radio("Подключение модели", list(MODEL_MODES), format_func=MODEL_MODES.__getitem__)
            if supports_model_switch:
                try:
                    llm = configured_model(mode, setting)
                    st.caption(f"Модель · {llm.model}")
                except LLMError as error:
                    st.warning(str(error))
            else:
                st.caption("Выбор подключения в макете.")
        model_unavailable = supports_model_switch and llm is None
        history = histories.setdefault((system_id, mode), [])
        st.button("Очистить диалог", disabled=not history, on_click=history.clear)
        st.markdown("#### Примеры вопросов")
        for label, scenario in SCENARIOS.items():
            if st.button(label, width="stretch", help=scenario["question"], disabled=model_unavailable):
                example_question = scenario["question"]
        with st.expander("Документы"):
            for document in documents.values():
                st.link_button(document["title"], document["url"])
                if document.get("edition"):
                    st.caption(document["edition"])

    for message in history:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.text(message["text"])
        else:
            show_answer(documents, message["result"])

    typed_question = st.chat_input("Напишите вопрос о закупках", max_chars=2000, disabled=model_unavailable)
    question = (typed_question or example_question or "").strip()
    if not question:
        return

    with st.chat_message("user"):
        st.text(question)
    try:
        with st.spinner("Ищем ответ…"):
            if llm is not None:
                result = backend.answer(question, system_id, llm=llm)
            elif backend:
                result = backend.answer(question, system_id)
            else:
                result = demo_answer(question)
            answer = result["answer"].strip()
            if not answer:
                raise ValueError("Backend returned an empty answer")
            result = {
                "answer": answer,
                "citations": clean_pages(result["citations"]),
                "ranked_pages": clean_pages(result["ranked_pages"])[:5],
            }
    except LLMError as error:
        st.error(str(error))
        return
    except Exception:
        logging.exception("Failed to answer with %s", system_id)
        st.error("Не удалось получить ответ от выбранной версии. Повторите запрос или выберите другую версию.")
        return

    history.extend([{"role": "user", "text": question}, {"role": "assistant", "result": result}])
    st.rerun()


if __name__ == "__main__":
    main()
