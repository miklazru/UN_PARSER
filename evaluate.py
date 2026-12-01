import argparse
import hashlib
import json
import platform
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SYSTEM_PROMPT = """Ты отвечаешь на вопросы о закупочных регламентах ООН.
Отвечай на русском. Указывай организацию и редакцию, если они известны.
Не выдумывай факты и ссылки. Если сведений недостаточно, явно скажи об этом.
У тебя нет доступа к PDF-корпусу проекта.
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def api(base_url, endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()

    if not args.mock and not args.model:
        parser.error("Укажи --model или --mock")

    dataset = Path(args.dataset)
    questions = read_jsonl(dataset)
    if not questions:
        raise ValueError("Датасет пуст")

    ids = []
    for item in questions:
        if not isinstance(item.get("id"), str):
            raise ValueError("Каждый вопрос должен иметь строковый id")
        if not isinstance(item.get("question"), str):
            raise ValueError(f"Нет текста вопроса: {item['id']}")
        ids.append(item["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("В датасете повторяются id")

    options = {
        "temperature": 0,
        "seed": 42,
        "num_ctx": 4096,
        "num_predict": 512,
    }

    model_digest = "mock"
    ollama_version = None
    if not args.mock:
        models = api(args.url, "/api/tags")["models"]
        model = next(
            (m for m in models if m["name"] == args.model), None
        )
        if model is None:
            available = ", ".join(m["name"] for m in models)
            raise ValueError(
                f"Модель не найдена. Укажи точное имя из ollama list: {available}"
            )
        model_digest = model["digest"]
        ollama_version = api(args.url, "/api/version")["version"]

    manifest = {
        "schema_version": 1,
        "mode": "mock" if args.mock else "ollama",
        "model": None if args.mock else args.model,
        "model_digest": model_digest,
        "ollama_version": ollama_version,
        "dataset_sha256": digest(dataset.read_bytes()),
        "runner_sha256": digest(Path(__file__).read_bytes()),
        "system_prompt": SYSTEM_PROMPT,
        "options": options,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    answers_path = output / "answers.jsonl"

    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError(
                "Настройки или окружение изменились. Используй новую папку --out."
            )
    else:
        if answers_path.exists():
            raise ValueError("Есть ответы без manifest.json: используй новую папку")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    existing = read_jsonl(answers_path) if answers_path.exists() else []
    done = {item["id"] for item in existing}
    if len(done) != len(existing) or not done.issubset(set(ids)):
        raise ValueError("Некорректные или повторные id в сохранённых ответах")

    for index, item in enumerate(questions, start=1):
        if item["id"] in done:
            print(f"[{index}/{len(questions)}] Уже сохранён: {item['id']}")
            continue

        print(f"[{index}/{len(questions)}] Запрос: {item['id']}", flush=True)

        if args.mock:
            answer = "[MOCK] Проверка раннера. Это не ответ модели."
            metadata = {}
        else:
            response = api(
                args.url,
                "/api/chat",
                {
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": item["question"]},
                    ],
                    "stream": False,
                    "options": options,
                    "keep_alive": 0,
                },
            )
            answer = response["message"]["content"].strip()
            if not answer:
                raise ValueError("Модель вернула пустой ответ")
            metadata = {
                key: response.get(key)
                for key in (
                    "prompt_eval_count", "eval_count",
                    "total_duration", "done_reason",
                )
            }

        record = {
            "id": item["id"],
            "question": item["question"],
            "answer": answer,
            "citations": [],
            "ranked_pages": [],
            "metadata": metadata,
        }
        with answers_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        done.add(item["id"])

    # Заготовка для ручной проверки, отдельно от ответов модели.
    review_path = output / "review.jsonl"
    if not review_path.exists():
        answers = {r["id"]: r for r in read_jsonl(answers_path)}
        with review_path.open("w", encoding="utf-8") as file:
            for item in questions:
                review = {
                    "id": item["id"],
                    "question": item["question"],
                    "expected_answer": item.get("expected_answer"),
                    "gold_pages": item.get("gold_pages", []),
                    "answer": answers[item["id"]]["answer"],
                    "pass": None,
                    "unsupported_claims": None,
                    "reason": "",
                }
                file.write(json.dumps(review, ensure_ascii=False) + "\n")

    print(f"Готово: {len(done)} ответов. Папка: {output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        sys.exit(1)