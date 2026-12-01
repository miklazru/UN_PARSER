# Закупки ООН — QA-ассистент

Streamlit-интерфейс для проекта по закупочным регламентам Секретариата ООН и UNOPS. Чат показывает ответ, ссылки на цитируемые PDF-страницы и первые пять страниц поисковой выдачи. История хранится отдельно для каждой версии в текущей сессии.

## Запуск

Проверено в WSL с Python 3.10. Выполняйте команды из папки проекта.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Интерфейс по умолчанию открывается как явно помеченный макет с тремя подготовленными ответами. Кнопки в боковой панели показывают ответ про порог RFQ, поиск раздела про опоздавшие заявки и запрос недостающих сведений о тендере. Вопросы макета не входят в тестовый набор D3.

## Локальный запуск V1

V1 подключается через `QA_BACKEND_MODULE=qa_backend`. Модуль возвращает идентификаторы из `documents.json` и использует выбранную в Streamlit модель для генерации. Для локального запуска с Qwen 2.5 7B задайте `QA_OLLAMA_MODEL`.

```bash
QA_BACKEND_MODULE=qa_backend QA_OLLAMA_MODEL=qwen2.5:7b \
  .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Если Ollama уже установлена, запустите в отдельном терминале `ollama serve` и скачайте модель командой `ollama pull qwen2.5:7b`. На macOS можно использовать распакованную сборку Ollama в каталоге `.runtime` и хранить модель в папке проекта.

```bash
OLLAMA_MODELS="$PWD/models/ollama" OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 \
  .runtime/Ollama.app/Contents/Resources/ollama serve
```

Перевод русского запроса выполняется в локальной Ollama независимо от выбранной модели генерации. Значения по умолчанию для `OLLAMA_URL` и `OLLAMA_MODEL` — `http://127.0.0.1:11434` и `qwen2.5:7b`. CLI использует их и для генерации. Если Ollama недоступна, поиск использует исходный запрос.

Для подготовки индекса положите источники из `documents.json` в `data/pdfs/<doc_id>.pdf`. В `models/multilingual-e5-small/` нужны `tokenizer.json` и `onnx/model.onnx`, сохранённый как `model.onnx`, из [ревизии E5-small 614241f](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3). Запускайте команды из корня репозитория.

```bash
.venv/bin/python -m rag_v1 extract
.venv/bin/python -m rag_v1 build
.venv/bin/python -m rag_v1 search 'Где находится таблица 2 поправки UNOPS 2024/07?'
.venv/bin/python -m rag_v1 evaluate benchmark/d2_test.jsonl
```

Постраничный корпус `data/pages.jsonl` и фрагменты `data/chunks.jsonl` доступны остальным версиям. Для выдачи сырых фрагментов по косинусному сходству используйте `get_index().search(question, top_k=10, unique_pages=False, use_metadata=False, translate_query=False)` из `rag_v1.answer`. [Сравнение вариантов поиска и результаты V1](V1_RESULTS.md)

## Версии V2–V5 (пакет rag_extra)

Все версии используют общий корпус (`data/pages.jsonl`, `data/chunks.jsonl`), общий dense-индекс V1,
общую генерацию `rag_v1.answer.generate()` с одинаковым бюджетом контекста (1200 токенов) и единый
интерфейс `answer(question, system_id, *, llm=None)`. `qa_backend.py` маршрутизирует v1–v5.

| Версия | Алгоритм поиска |
|---|---|
| v2 · Hybrid | BM25 (`rank_bm25`, токены с номерами разделов вида `7.3`, `2024/07`) + dense-выдача, объединение через Reciprocal Rank Fusion (k=60, по 30 кандидатов на канал), дедупликация до 5 уникальных страниц |
| v3 · Parent–child | Поиск по коротким фрагментам (10 дочерних), в LLM уходит родительская страница целиком |
| v4 · Hybrid + reranker | 50 hybrid-кандидатов переранжируются мультиязычным cross-encoder `jina-reranker-v2-base-multilingual` (ONNX int8, CPU), запрос остаётся на русском |
| v5 · Декомпозиция | LLM делит вопрос на ≤3 подвопроса, по каждому hybrid-поиск (3 страницы), слияние round-robin до 5 страниц, единый ответ |

Перевод русского запроса для поиска выполняет локальная Ollama (`rag_v1.query`). На этой машине
установлена `qwen2.5vl:7b`, поэтому задавайте `OLLAMA_MODEL=qwen2.5vl:7b` (и `QA_OLLAMA_MODEL` для демо).
Reranker скачивается в `models/jina-reranker-v2-base-multilingual/` (`onnx/model_quantized.onnx` →
`model.onnx` и `tokenizer.json` с HuggingFace).

```bash
python -m rag_extra search "Где описано, что UNOPS делает с заявками после срока подачи?" --system v2
python -m rag_extra answer "Каков порог RFQ у Секретариата ООН?" --system v3
python -m rag_extra evaluate benchmark/d2_test.jsonl --system v2
python -m rag_extra dev benchmark/d2_dev.jsonl --systems v2,v3,v4,v5 --top-k 3,5
```

Эксперимент на dev-наборе (9 вопросов, `results/v2_v3_dev.json`, `results/v4_v5_dev.json`):
recall@5 = 0.889 у v2/v3/v5, MRR@5: v3/v5 = 0.833, v2 = 0.759; v4 (int8 reranker) = 0.778/0.574 —
переранжирование на этом наборе ухудшает выдачу. Общий промах всех версий — dev-s07 (§11.4.2 Types of
LTAs, стр. 133): фрагмент лежит на ~400-м месте dense из-за несовпадения лексики запроса и текста.
top_k=3 и top_k=5 дают одинаковый recall (все найденные эталоны попадают в первую тройку).

## GigaChat (API-режим демо)

`gigachat.py` добавляет режим «GigaChat API» в переключатель моделей (`llm.configured_model`,
`app.py`). Токен OAuth обновляется автоматически (живёт 30 минут). Настройки в
`.streamlit/secrets.toml`: `GIGACHAT_AUTH_KEY` (одна Base64-строка «Ключ авторизации» из кабинета,
без точек), `GIGACHAT_SCOPE`, `GIGACHAT_MODEL`. TLS серверов Сбера требует CA Минцифры:
`models/russian_trusted_ca_bundle.pem` (root + sub CA с gu-st.ru). Ключ в формате
`base64(uuid).secret` сервером не принимается — нужен именно готовый ключ авторизации из кабинета.

## Подключение ассистентов команды

Положите Python-модуль с реализациями в корень проекта и задайте его имя в `QA_BACKEND_MODULE`. Например, для `qa_backend.py` выполните:

```bash
QA_BACKEND_MODULE=qa_backend python -m streamlit run app.py
```

Чтобы включить переключатель «Локальная Ollama / Через API», модуль экспортирует `answer(question, system_id, *, llm)`. RAG-поиск и формирование ссылок остаются в модуле. Для вызова генерации передайте в `llm.complete(messages)` обычный список сообщений `{"role": ..., "content": ...}`. Метод возвращает текст. Модули с прежней сигнатурой `answer(question, system_id)` используют собственное подключение модели.

`question` — строка с текущим вопросом. `system_id` — ключ словаря `SYSTEMS` или одно из `v1`, `v2`, `v3` при стандартном наборе. Выбор RAG-версии независим от выбора модели. Возвращаемый словарь имеет форму:

```json
{
  "answer": "Текст ответа на русском",
  "citations": [{"doc_id": "unops_pm_rev7", "pdf_page": 93}],
  "ranked_pages": [{"doc_id": "unops_pm_rev7", "pdf_page": 93}]
}
```

`pdf_page` — физическая страница PDF с нумерацией от 1. `citations` содержит страницы, которые подтверждают ответ. `ranked_pages` содержит выдачу поиска в порядке релевантности. Оба списка могут быть пустыми. Используйте `doc_id` из `documents.json`. При необходимости модуль может объявить `DOCUMENTS` с дополнительными записями в том же формате и `SYSTEMS` со словарём `{id: название}` для списка реально подключённых версий.

### Настройки моделей

Параметры читаются из переменных окружения или из `.streamlit/secrets.toml`. Заполните значения для нужных режимов. Для Ollama используйте точное имя установленной модели из `ollama list`. API-режим вызывает `/chat/completions` у OpenAI-совместимого провайдера по HTTPS.

```toml
QA_BACKEND_MODULE = "qa_backend"
QA_OLLAMA_MODEL = "имя-модели-в-ollama"
QA_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
QA_API_MODEL = "имя-модели-у-провайдера"
QA_API_BASE_URL = "https://your-provider.example/v1"
QA_API_KEY = "ключ"
```

В режиме API запрос и контекст, который RAG добавит в `messages`, отправляются провайдеру. В режиме Ollama Streamlit обращается к настроенному серверу Ollama. Значение `127.0.0.1` подходит, когда Ollama и Streamlit запущены в одном окружении, например в одном WSL.

## Онлайн-демо

Точка входа на Streamlit Community Cloud — `app.py` в корне этого каталога. Для командной версии добавьте зависимости RAG-модуля в `requirements.txt` и задайте `QA_BACKEND_MODULE` и необходимые ключи в настройках секретов хостинга. После публикации откройте ссылку из другой сессии и проверьте три сценария и переход на PDF-страницу. [Руководство Streamlit по развёртыванию](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Датасет D3

В `benchmark/d3_test.jsonl` лежат 12 тестовых вопросов, в `benchmark/d3_dev.jsonl` — три отдельных вопроса для настройки, в `benchmark/D3.md` — метрики, промпт судьи и примеры для презентации.
