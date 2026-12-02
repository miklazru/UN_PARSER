import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "benchmark/d1_test.jsonl"

# Для каждого вопроса: выполнены ли required_facts в порядке датасета.
FACTS = {
    "qwen": [
        [1, 0], [0, 1], [0, 0], [0, 0],
        [1, 1], [0, 0], [0, 0], [1],
        [0, 0, 0, 0], [1, 0], [0, 0, 0], [1],
    ],
    "llama": [
        [1, 0], [0, 0], [0, 0], [0, 0],
        [1, 1], [0, 0], [0, 0], [0],
        [0, 0, 0, 0], [0, 0], [0, 0, 0], [0],
    ],
    "v1": [
        [1, 1], [0, 1], [0, 1], [1, 1],
        [1, 1], [1, 1], [0, 0], [1],
        [1, 1, 1, 1], [1, 1], [1, 0, 0], [1],
    ],
    "v2": [
        [1, 1], [0, 1], [1, 1], [1, 1],
        [1, 1], [1, 1], [0, 0], [1],
        [1, 1, 1, 1], [1, 1], [1, 0, 0], [1],
    ],
    "v3": [
        [1, 1], [0, 1], [1, 1], [1, 1],
        [1, 1], [1, 1], [0, 0], [1],
        [1, 1, 1, 1], [1, 1], [1, 1, 1], [1],
    ],
}

NOTES = {
    ("qwen", 5): "Рыночная цель и запрет квалификации переданы; пояснения спорные.",
    ("qwen", 8): "Основной запрет верен; историю изменения правила проверить.",
    ("llama", 5): "Обязательные факты есть, но ITB неверно назван запросом котировок.",
    ("v2", 1): "Факты верны, но часть ответа на китайском.",
    ("v2", 3): "Срочность трактуется как относящаяся к обоим действиям; проверить.",
    ("v2", 8): "Запрет верен; утверждение об обязательном аукционе проверить.",
    ("v3", 3): "Срочность трактуется как относящаяся к обоим действиям; проверить.",
    ("v3", 11): "Обязательства организации переданы неясно; проверить трактовку.",
}


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    dataset = read_jsonl(DATASET)
    gold = {row["id"]: row for row in dataset}
    expected = {f"d1-{i:02d}" for i in range(1, 13)}
    if len(dataset) != 12 or set(gold) != expected:
        raise ValueError("Ожидались 12 уникальных вопросов D1")

    summary = []

    for system, assessments in FACTS.items():
        folder = ROOT / "runs" / f"{system}_d1"
        answers_path = folder / "answers.jsonl"
        answers = read_jsonl(answers_path)
        by_id = {row["id"]: row for row in answers}
        if len(answers) != 12 or set(by_id) != expected:
            raise ValueError(f"{system}: неверный набор ответов")

        proposed = folder / "review.proposed.jsonl"
        checked = folder / "review.checked.jsonl"

        # Предложенную разметку создаём один раз.
        if not proposed.exists() and not checked.exists():
            reviews = []
            for number, flags in enumerate(assessments, 1):
                key = f"d1-{number:02d}"
                item = gold[key]
                if len(flags) != len(item["required_facts"]):
                    raise ValueError(f"{key}: изменился список обязательных фактов")

                missing = [
                    fact for fact, flag in zip(item["required_facts"], flags)
                    if not flag
                ]
                note = NOTES.get((system, number), "")
                reviews.append({
                    **by_id[key],
                    "expected_answer": item["expected_answer"],
                    "required_facts": item["required_facts"],
                    "gold_pages": item["gold_pages"],
                    "fact_checks": [bool(flag) for flag in flags],
                    "pass": all(flags),
                    "reason": (
                        "Все обязательные факты переданы."
                        if not missing else "Не выполнено: " + "; ".join(missing)
                    ),
                    "note": note,
                    "borderline": bool(note) or number == 2,
                    "review_status": "awaiting_second_review",
                    "reviewer": "ChatGPT-assisted",
                    "rubric": "D1-required-facts-v1",
                    "dataset_sha256": sha(DATASET),
                    "answer_sha256": hashlib.sha256(
                        by_id[key]["answer"].encode("utf-8")
                    ).hexdigest(),
                })
            proposed.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reviews),
                encoding="utf-8",
            )

        path = checked if checked.exists() else proposed
        reviews = read_jsonl(path)
        if len(reviews) != 12 or {r["id"] for r in reviews} != expected:
            raise ValueError(f"{system}: неполная разметка")

        for row in reviews:
            if row["answer"] != by_id[row["id"]]["answer"]:
                raise ValueError(f"{system}/{row['id']}: ответ изменён")
            if row.get("dataset_sha256") != sha(DATASET):
                raise ValueError(f"{system}: датасет изменён после разметки")
            if type(row.get("pass")) is not bool or not row.get("reason"):
                raise ValueError("Нужны pass и reason")
            if checked.exists() and (
                row.get("review_status") != "human_checked"
                or not row.get("human_reviewer")
            ):
                raise ValueError("Нужны отметка проверки и имя проверяющего")

        passed = sum(row["pass"] for row in reviews)
        result = {
            "system": f"{system}_d1",
            "n": 12,
            "passed": passed,
            "pass_rate": passed / 12,
            "status": "human_checked" if checked.exists() else "draft_not_final",
            "review_source": str(path.relative_to(ROOT)),
            "review_sha256": sha(path),
            "answers_sha256": sha(answers_path),
            "dataset_sha256": sha(DATASET),
        }
        summary.append(result)
        print(f"{system}: {passed}/12 = {passed / 12:.1%} ({result['status']})")

    (ROOT / "runs/d1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
