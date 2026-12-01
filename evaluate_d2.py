import argparse
import json
import platform
from pathlib import Path

from evaluate import api, digest, read_jsonl

ROOT = Path(__file__).resolve().parent

PROMPT = """Найди источники для запроса о закупочных регламентах.
Ты получаешь только перечень документов, без их текста и без веб-поиска.
Предложи до пяти уникальных PDF-страниц по убыванию релевантности.
Используй doc_id из перечня. Нумерация PDF начинается с 1.
Если не можешь предложить источники, верни пустой список.
Верни только JSON:
{"ranked_pages": [{"doc_id": "...", "pdf_page": 1}]}
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "ranked_pages": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "pdf_page": {"type": "integer", "minimum": 1},
                },
                "required": ["doc_id", "pdf_page"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ranked_pages"],
    "additionalProperties": False,
}


def unique_pages(items):
    if not isinstance(items, list):
        raise ValueError("ranked_pages должен быть списком")
    result = []
    for item in items:
        doc, page = item["doc_id"], item["pdf_page"]
        if not isinstance(doc, str) or type(page) is not int or page < 1:
            raise ValueError("Некорректный формат страницы")
        if (doc, page) not in result:
            result.append((doc, page))
    return result[:5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    rows = read_jsonl(dataset)
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Пустой датасет или повторные id")

    documents_path = ROOT / "documents.json"
    documents = json.loads(documents_path.read_text(encoding="utf-8"))
    catalog = {
        key: {field: value[field] for field in ("title", "edition", "pdf_pages")}
        for key, value in documents.items()
    }

    for row in rows:
        if not row["gold_pages"]:
            raise ValueError(f"{row['id']}: отсутствуют эталонные страницы")
        for page in row["gold_pages"]:
            doc, number = page["doc_id"], page["pdf_page"]
            if (
                doc not in catalog or type(number) is not int
                or not 1 <= number <= catalog[doc]["pdf_pages"]
            ):
                raise ValueError(f"{row['id']}: неверная эталонная страница")

    models = api(args.url, "/api/tags")["models"]
    model = next((m for m in models if m["name"] == args.model), None)
    if model is None:
        raise ValueError("Модель не найдена: проверь ollama list")

    options = {
        "temperature": 0, "seed": 42,
        "num_ctx": 4096, "num_predict": 512,
    }
    manifest = {
        "task": "D2 document-list-only baseline",
        "model": args.model,
        "model_digest": model["digest"],
        "ollama_version": api(args.url, "/api/version")["version"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dataset_sha256": digest(dataset.read_bytes()),
        "documents_sha256": digest(documents_path.read_bytes()),
        "runner_sha256": digest(Path(__file__).read_bytes()),
        "helper_sha256": digest((ROOT / "evaluate.py").read_bytes()),
        "prompt": PROMPT,
        "catalog": catalog,
        "options": options,
        "response_schema": SCHEMA,
    }

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    answers_path = output / "answers.jsonl"

    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Настройки изменились: укажи новую папку --out")
    else:
        if answers_path.exists():
            raise ValueError("Ответы без manifest: укажи новую папку --out")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    saved = read_jsonl(answers_path) if answers_path.exists() else []
    done = {r["id"]: r for r in saved}
    if len(done) != len(saved) or not set(done).issubset(ids):
        raise ValueError("Повторные или неизвестные id в ответах")

    for row in rows:
        if row["id"] in done:
            print("Уже сохранён:", row["id"])
            continue

        print("Запрос:", row["id"], flush=True)
        response = api(args.url, "/api/chat", {
            "model": args.model,
            "messages": [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": json.dumps({
                    "documents": catalog,
                    "question": row["question"],
                }, ensure_ascii=False)},
            ],
            "format": SCHEMA,
            "options": options,
            "stream": False,
            "keep_alive": 0,
        })
        raw = response["message"]["content"]
        record = {
            "id": row["id"], "raw_response": raw,
            "done_reason": response.get("done_reason"),
        }
        try:
            if response.get("done_reason") == "length":
                raise ValueError("Ответ обрезан лимитом токенов")
            pages = unique_pages(json.loads(raw)["ranked_pages"])
            record["ranked_pages"] = [
                {"doc_id": doc, "pdf_page": page} for doc, page in pages
            ]
        except (ValueError, KeyError, TypeError) as error:
            record["ranked_pages"] = []
            record["format_error"] = str(error)

        with answers_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        done[row["id"]] = record

    results = []
    for row in rows:
        gold = {(p["doc_id"], p["pdf_page"]) for p in row["gold_pages"]}
        predicted = unique_pages(done[row["id"]]["ranked_pages"])
        ranks = [i for i, page in enumerate(predicted, 1) if page in gold]
        results.append({
            "id": row["id"],
            "recall_at_3": len(gold.intersection(predicted[:3])) / len(gold),
            "recall_at_5": len(gold.intersection(predicted)) / len(gold),
            "mrr_at_5": 1 / ranks[0] if ranks else 0,
        })

    summary = {
        "model": args.model,
        "questions": len(rows),
        "format_errors": sum("format_error" in r for r in done.values()),
        **{
            metric: sum(r[metric] for r in results) / len(results)
            for metric in ("recall_at_3", "recall_at_5", "mrr_at_5")
        },
        "answers_sha256": digest(answers_path.read_bytes()),
    }
    (output / "metrics.json").write_text(
        json.dumps({**summary, "results": results},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
