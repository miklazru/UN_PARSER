import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from evaluate import api, digest, read_jsonl

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Общий раннер RAG")
parser.add_argument("--backend", default="qa_backend")
parser.add_argument("--system", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--model", default="qwen2.5:7b")
args = parser.parse_args()

os.environ["OLLAMA_MODEL"] = args.model
os.environ["OLLAMA_URL"] = "http://localhost:11434"
os.environ["QA_OLLAMA_MODEL"] = args.model
os.environ["QA_OLLAMA_BASE_URL"] = "http://localhost:11434/v1"

backend = importlib.import_module(args.backend)
answer = backend.answer

if hasattr(backend, "SYSTEMS") and args.system not in backend.SYSTEMS:
    raise ValueError(
        f"Система {args.system} отсутствует. Доступны: {list(backend.SYSTEMS)}"
    )

DATASET = ROOT / args.dataset
OUTPUT = ROOT / args.out


def main():
    rows = read_jsonl(DATASET)
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Пустой датасет или повторные id")

    models = api(os.environ["OLLAMA_URL"], "/api/tags")["models"]
    # model = next(m for m in models if m["name"] == "qwen2.5:7b")
    model = next(
        (m for m in models if m["name"] == args.model), None
    )
    if model is None:
        raise ValueError(f"Модель {args.model} не установлена")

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
        # Дополнительно фиксируем весь отслеживаемый Python-код проекта.
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "*.py"],
        cwd=ROOT,
    ).decode("utf-8").split("\0")

    paths.extend(ROOT / name for name in tracked if name)
    paths.append(Path(backend.__file__).resolve())
    paths = sorted(set(paths))
    manifest = {
        # "system": "v1",
        "system": args.system,
        "backend": args.backend,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "model": model["name"],
        "model_digest": model["digest"],
        "ollama_version": api(
            os.environ["OLLAMA_URL"], "/api/version"
        )["version"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        # "context_pages": 5,
        "backend_settings": "defaults from recorded backend source",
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
        # result = answer(row["question"], "v1")
        result = answer(row["question"], args.system)
        for field in ("citations", "ranked_pages"):
            if not isinstance(result.get(field), list):
                raise ValueError(f"Backend должен вернуть список {field}")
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
