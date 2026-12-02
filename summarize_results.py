import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"

SYSTEMS = [
    ("Qwen 2.5 7B", "qwen_d3", RUNS / "qwen_d2_test/metrics.json"),
    ("Llama 3.1 8B", "llama_d3", RUNS / "llama_d2_test/metrics.json"),
    ("V1 + Qwen", "v1_d3", RUNS / "v1/d2_test.json"),
    ("V2", "v2_d3", RUNS / "v2/d2_test.json"),
    ("V3", "v3_d3", RUNS / "v3/d2_test.json"),
]


def load(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def rate(value):
    if value is None:
        return "—"
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"Некорректная метрика: {value}")
    return f"{value * 100:.1f}%"


def mrr(value):
    if value is None:
        return "—"
    rate(value)  # Проверка диапазона.
    return f"{value:.3f}"


def main():
    d1_summary = load(RUNS / "d1_summary.json") or []
    d1_by_system = {item["system"]: item for item in d1_summary}
    d3_summary = load(RUNS / "d3_summary.draft.json") or []
    d3_by_system = {item["system"]: item for item in d3_summary}
    if len(d3_by_system) != len(d3_summary):
        raise ValueError("Повторные системы в сводке D3")

    headers = [
        "Система", "D1", "D2 N",
        "Recall@3 ↑", "Recall@5 ↑", "MRR@5 ↑",
        "D3 N", "Корректная реакция ↑",
        "Галлюцинации ↓", "D3, заявления о доступе (число)", "Статус D3",
    ]
    table = []
    provenance = []

    for name, key, d2_path in SYSTEMS:
        d1 = d1_by_system.get(key.replace("_d3", "_d1"))
        if d1 and d1["n"] != 12:
            raise ValueError(f"{name}: ожидалось 12 вопросов D1")
        d2 = load(d2_path)
        d3 = d3_by_system.get(key)

        if d2:
            if d2["questions"] != 12:
                raise ValueError(f"{name}: ожидалось 12 тестовых вопросов D2")
            if d2.get("format_errors", 0):
                print(
                    f"Внимание: {name}, ошибок формата D2: "
                    f"{d2['format_errors']}"
                )

        if d3 and d3["n"] != 12:
            raise ValueError(f"{name}: ожидалось 12 тестовых вопросов D3")

        d3_status = "Нет оценки"
        if d3:
            d3_status = "Черновик"
            if d3.get("status") == "human_checked":
                d3_status = "Проверено человеком"
            elif d3.get("status") == "partially_human_checked":
                d3_status = f"Проверено {d3['human_reviewed']}/{d3['n']}"

        row = [
            name,
            # "—",
            (
                rate(d1["pass_rate"])
                + (" (черновик)" if d1["status"] != "human_checked" else "")
            ) if d1 else "—",
            str(d2["questions"]) if d2 else "—",
            rate(d2.get("recall_at_3")) if d2 else "—",
            rate(d2.get("recall_at_5")) if d2 else "—",
            mrr(d2.get("mrr_at_5")) if d2 else "—",
            str(d3["n"]) if d3 else "—",
            rate(d3["pass_rate"]) if d3 else "—",
            rate(d3["hallucination_rate"]) if d3 else "—",
            str(d3["source_access_issues"]) if d3 and "source_access_issues" in d3 else "—",
            d3_status,
        ]
        table.append(row)
        provenance.append({
            "system": name,
            "d1_source": d1["review_source"] if d1 else None,
            "d2_source": str(d2_path.relative_to(ROOT)) if d2 else None,
            "d3_source": "runs/d3_summary.draft.json" if d3 else None,
            "d3_key": key if d3 else None,
        })

    output = RUNS / "summary"
    output.mkdir(parents=True, exist_ok=True)

    # UTF-8 BOM помогает Excel правильно открыть кириллицу.
    with (output / "results.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(table)

    markdown = [
        "# Результаты тестовых прогонов",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(row) + " |" for row in table],
        "",
        "- Статус D3 показывает, сколько ответов прошло вторую проверку.",
        "- Заявления о доступе — случаи, когда модель утверждает, что проверяла недоступные ей источники. Этот показатель считается отдельно от галлюцинаций.",
        "- D2: RAG ищет в PDF; бейзлайны получают только перечень документов.",
        "- Прочерк означает отсутствие оценки, а не нулевой результат.",
        # "- D1 пока не подключён к этой сводке.",
        "- D1: доля ответов со всеми обязательными фактами; черновые оценки требуют проверки.",
        "- Dev-наборы исключены. Настройки систем могут различаться.",
        "",
    ]
    (output / "results.md").write_text(
        "\n".join(markdown), encoding="utf-8"
    )
    (output / "sources.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n".join(markdown))
    print(f"Файлы сохранены: {output}")


if __name__ == "__main__":
    main()
