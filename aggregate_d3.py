import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main():
    summary = []

    for folder in sorted(RUNS.glob("*_d3")):
        # Проверенная человеком версия имеет приоритет.
        reviewed = folder / "review.checked.jsonl"
        proposed = folder / "review.proposed.jsonl"
        review_path = reviewed if reviewed.exists() else proposed
        if not review_path.exists():
            continue

        answers_path = folder / "answers.jsonl"
        answers = read_jsonl(answers_path)
        reviews = read_jsonl(review_path)

        answers_by_id = {r["id"]: r for r in answers}
        reviews_by_id = {r["id"]: r for r in reviews}

        if (
            not answers
            or len(answers_by_id) != len(answers)
            or len(reviews_by_id) != len(reviews)
            or set(answers_by_id) != set(reviews_by_id)
        ):
            raise ValueError(f"{folder.name}: не совпадают id ответов и оценок")

        for row in reviews:
            answer = answers_by_id[row["id"]]["answer"]
            if row["answer"] != answer:
                raise ValueError(f"{row['id']}: текст ответа изменён")
            if type(row.get("pass")) is not bool:
                raise ValueError(f"{row['id']}: pass должен быть true или false")
            claims = row.get("unsupported_claims")
            if not isinstance(claims, list) or not all(
                isinstance(claim, str) and claim.strip() for claim in claims
            ):
                raise ValueError(f"{row['id']}: неверный unsupported_claims")
            if not isinstance(row.get("reason"), str) or not row["reason"].strip():
                raise ValueError(f"{row['id']}: нужно обоснование")

            human_checked = row.get("review_status") == "human_checked"
            if reviewed.exists() and not human_checked:
                raise ValueError(f"{row['id']}: не отмечена проверка человеком")
            if human_checked and not str(row.get("human_reviewer", "")).strip():
                raise ValueError(f"{row['id']}: не указан human_reviewer")
            if type(row.get("source_access_issue", False)) is not bool:
                raise ValueError(f"{row['id']}: source_access_issue должен быть true или false")

        n = len(reviews)
        passed = sum(r["pass"] for r in reviews)
        hallucinated = sum(bool(r["unsupported_claims"]) for r in reviews)

        human_reviewed = sum(row.get("review_status") == "human_checked" for row in reviews)
        status = "draft_not_final"
        if human_reviewed == n:
            status = "human_checked"
        elif human_reviewed:
            status = "partially_human_checked"

        result = {
            "system": folder.name,
            "status": status,
            "human_reviewed": human_reviewed,
            "source_access_issues": sum(row.get("source_access_issue", False) for row in reviews),
            "n": n,
            "passed": passed,
            "pass_rate": passed / n,
            "hallucinated": hallucinated,
            "hallucination_rate": hallucinated / n,
            "review_source": str(review_path.relative_to(ROOT)),
            "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
            "answers_sha256": hashlib.sha256(answers_path.read_bytes()).hexdigest(),
        }
        summary.append(result)
        print(
            f"{folder.name}: зачёт {passed}/{n}; "
            f"галлюцинации {hallucinated}/{n}; {result['status']}"
        )

    if not summary:
        raise ValueError("Нет файлов с разметкой D3")

    # Сохраняем прежнее имя для совместимости с общей таблицей.
    target = RUNS / "d3_summary.draft.json"
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
