import json
import os
import platform
import subprocess
from pathlib import Path

# Устанавливаем до импорта RAG.
os.environ["OLLAMA_MODEL"] = "qwen2.5:7b"
os.environ["OLLAMA_URL"] = "http://localhost:11434"

from evaluate import api, digest, read_jsonl
from rag_v1.answer import answer

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "benchmark/d3_test.jsonl"
OUTPUT = ROOT / "runs/v1_d3"


def main():
    rows = read_jsonl(DATASET)
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Пустой датасет или повторные id")

    models = api(os.environ["OLLAMA_URL"], "/api/tags")["models"]
    model = next(m for m in models if m["name"] == "qwen2.5:7b")

    # Фиксируем код, корпус и индекс для повторения эксперимента.
    paths = [
        DATASET,
        ROOT / "documents.json",
        ROOT / "data/manifest.json",
        ROOT / "data/pages.jsonl",
        ROOT / "data/chunks.jsonl",
        ROOT / "data/dense_index.npz",
        ROOT / "models/multilingual-e5-small/tokenizer.json",
        ROOT / "models/multilingual-e5-small/model.onnx",
        ROOT / "evaluate.py",
        Path(__file__).resolve(),
        *sorted((ROOT / "rag_v1").glob("*.py")),
    ]
    manifest = {
        "system": "v1",
        "model": model["name"],
        "model_digest": model["digest"],
        "ollama_version": api(
            os.environ["OLLAMA_URL"], "/api/version"
        )["version"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "context_pages": 5,
        "files_sha256": {
            str(path.relative_to(ROOT)): digest(path.read_bytes())
            for path in paths
        },
        "packages": subprocess.check_output(
            [os.sys.executable, "-m", "pip", "freeze"], text=True
        ).splitlines(),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    answers_path = OUTPUT / "answers.jsonl"

    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Окружение изменилось: задай новую папку OUTPUT")
    else:
        if answers_path.exists():
            raise ValueError("Найдены ответы без manifest")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    saved = read_jsonl(answers_path) if answers_path.exists() else []
    done = {row["id"]: row for row in saved}
    if len(done) != len(saved) or not set(done).issubset(ids):
        raise ValueError("Некорректные id сохранённых ответов")

    for index, row in enumerate(rows, 1):
        if row["id"] in done:
            print("Уже сохранён:", row["id"])
            continue

        print(f"[{index}/{len(rows)}] {row['id']}", flush=True)
        result = answer(row["question"], "v1")
        if not isinstance(result.get("answer"), str) or not result["answer"].strip():
            raise ValueError("V1 вернул пустой ответ")

        record = {
            "id": row["id"],
            "question": row["question"],
            **result,
        }
        with answers_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        done[row["id"]] = record

    review_path = OUTPUT / "review.jsonl"
    if not review_path.exists():
        with review_path.open("w", encoding="utf-8") as file:
            for row in rows:
                review = {
                    **done[row["id"]],
                    "expected_answer": row["expected_answer"],
                    "gold_pages": row["gold_pages"],
                    "pass": None,
                    "unsupported_claims": None,
                    "reason": "",
                }
                file.write(json.dumps(review, ensure_ascii=False) + "\n")

    print(f"Готово: {len(done)} ответов. {review_path}")


if __name__ == "__main__":
    main()
