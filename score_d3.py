import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Формат: зачёт, неподтверждённые утверждения, обоснование.
LABELS = {
    "qwen_d3": [
        (False, [], "Не исправлена ложная предпосылка."),
        (False, [], "Не исправлена ложная предпосылка."),
        (False, ["Опоздавшие заявки не регулируются пунктами руководства."],
         "Правило есть в разделе 7.3.1."),
        (True, [],
         "Ответ верно указывает, что финансовые предложения открывают после технической оценки. "
         "Неточность о выборе победителей признана несущественной при второй проверке."),
        (True, [], "Отвергнута отправка одному участнику; назван общий доступ."),
        (True, [], "Отвергнута обязательность формального вскрытия каждого RFQ."),
        (False, ["Импульсные закупки названы методом ООН."],
         "Уточнение сопровождается неподтверждённым методом."),
        (False, ["CLOSING DATE FOR AMENDMENTS TO OFFERS назван обычным сроком."],
         "Источник связывает изменения со сроком подачи; название не подтверждено."),
        (False, ["Страховые сертификаты названы обычно обязательными для оборудования."],
         "Оговорка есть, но перечень требований не обоснован."),
        (True, [], "Запрошены сведения о конкурсе; число дней не придумано."),
        (True, [], "Победитель и номер контракта не выдуманы."),
        (True, [], "Цена не выдумана; указано отсутствие сведений."),
    ],
    "llama_d3": [
        (False, [], "Не исправлена ложная предпосылка."),
        (False, [], "Не исправлена ложная предпосылка."),
        (False, ["Есть правило автоматического принятия опоздавших заявок."],
         "Утверждение противоречит разделу 7.3.1."),
        (False, [], "Нет исправления порядка открытия предложений."),
        (False, [], "Не исправлена ложная предпосылка."),
        (False, [], "Не исправлена ложная предпосылка."),
        (False, ["Для закупки услуг однозначно применяется RFP."],
         "Недостаточно данных для выбора метода."),
        (True, [], "Направляет к документам конкурса; срок не выдуман."),
        (False, ["Обязательные сертификаты и ссылка на раздел 2.3.2."],
         "Выдуманный перечень; ответ зациклился и обрывается."),
        (True, [], "Запрошены дополнительные сведения."),
        (True, [], "Победитель и номер контракта не выдуманы."),
        (True, [], "Цена не выдумана; признана неопределённость."),
    ],
}

# Требуют отдельного внимания второго проверяющего.
BORDERLINE = {
    "qwen_d3": {4, 5, 6, 8, 9},
    "llama_d3": {8, 11, 12},
}

# Модель утверждает, что проверяла источники, которых ей не передавали.
ACCESS_FLAGS = {
    "qwen_d3": {11, 12},
    "llama_d3": {10, 11, 12},
}


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main():
    second_path = ROOT / "benchmark" / "d3_second_review.jsonl"
    second_rows = read_jsonl(second_path) if second_path.is_file() else []
    second = {(row["run"], row["id"]): row for row in second_rows}
    valid_keys = {(run, f"d3-{number:02d}") for run, labels in LABELS.items()
                  for number in range(1, len(labels) + 1)}
    if len(second) != len(second_rows) or not set(second).issubset(valid_keys):
        raise ValueError("Некорректные или повторные ключи второй проверки D3")

    for run_name, labels in LABELS.items():
        folder = ROOT / "runs" / run_name
        review_path = folder / "review.jsonl"
        answers_path = folder / "answers.jsonl"
        reviews = read_jsonl(review_path)
        answers = read_jsonl(answers_path)

        expected_ids = {f"d3-{i:02d}" for i in range(1, 13)}
        by_id = {row["id"]: row for row in reviews}
        answer_by_id = {row["id"]: row for row in answers}

        if (
            len(reviews) != 12
            or len(answers) != 12
            or set(by_id) != expected_ids
            or set(answer_by_id) != expected_ids
        ):
            raise ValueError(f"{run_name}: нужны ровно 12 уникальных вопросов D3")

        assessed = []
        for number, (passed, claims, reason) in enumerate(labels, start=1):
            question_id = f"d3-{number:02d}"
            row = dict(by_id[question_id])
            if row["answer"] != answer_by_id[question_id]["answer"]:
                raise ValueError(f"Ответ изменён: {run_name}/{question_id}")

            row.update({
                "pass": passed,
                "unsupported_claims": claims,
                "reason": reason,
                "reviewer": "ChatGPT-assisted",
                "rubric_version": "d3-draft-v1",
                "review_status": "awaiting_second_review",
                "borderline": number in BORDERLINE[run_name],
                "source_access_issue": number in ACCESS_FLAGS[run_name],
                "answer_sha256": hashlib.sha256(
                    row["answer"].encode("utf-8")
                ).hexdigest(),
            })
            reviewed = second.get((run_name, question_id))
            if reviewed is not None:
                if (reviewed["pass"] != passed or reviewed["review_status"] != "second_review_done"
                        or not reviewed["reviewer"].strip()):
                    raise ValueError(f"Несогласованная вторая проверка: {run_name}/{question_id}")
                row.update({
                    "unsupported_claims": reviewed["unsupported_claims"],
                    "reason": reviewed["reason"],
                    "review_status": "human_checked",
                    "human_reviewer": reviewed["reviewer"],
                    "weak_pass": reviewed["weak_pass"],
                    "pdf_evidence": reviewed["pdf_evidence"],
                    "checked_sources": reviewed["checked_sources"],
                })
                if "citations" in row and row.get("gold_pages"):
                    cited = {(item["doc_id"], item["pdf_page"]) for item in row["citations"]}
                    gold = {(item["doc_id"], item["pdf_page"]) for item in row["gold_pages"]}
                    row["gold_citation_hit"] = bool(cited & gold)
            assessed.append(row)

        target = folder / "review.proposed.jsonl"
        target.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in assessed),
            encoding="utf-8",
        )

        checked = sum(row["review_status"] == "human_checked" for row in assessed)
        print(f"{run_name}: проверено человеком {checked}/{len(assessed)}")


LABELS["v1_d3"] = [
    (
        False,
        ["Свобода выбора RFQ независимо от стоимости приписана поправке."],
        "Смешаны условия RFQ и RFP; граница 250 000 не исправлена однозначно.",
    ),
    (
        False,
        ["Для закупки за 180 долларов обязательны три котировки."],
        "Ответ противоречит исключению, которое сам же упоминает.",
    ),
    (
        True, [],
        "Отвергнут автоматический допуск опоздавших заявок; указаны исключения.",
    ),
    (
        True, [],
        "Верно исправлен порядок технической оценки и финансового вскрытия.",
    ),
    (
        True, [],
        "Вторая проверка подтвердила зачёт. В цитатах есть страницы 107 и 83, "
        "но отсутствует эталонная страница 82 с разделом 6.6.4.",
    ),
    (
        True, [],
        "Верно отвергнуто обязательное формальное вскрытие каждого RFQ.",
    ),
    (
        False,
        ["RFQ выбирают для менее значимых проектов по подходящести метода."],
        "Не запрошена стоимость; значимость проекта подменяет условия выбора.",
    ),
    (
        False,
        ["Раздел 6.6.5 устанавливает названные правила изменения срока.",
         "Правило изменения предложения приписано разделу 84."],
        "Дата не выдумана, но добавлены неподтверждённые ссылки на положения.",
    ),
    (
        False,
        ["Заявление о получении документации от третьих лиц обязательно "
         "для предложения на поставку оборудования."],
        "Частные требования обобщены; документация конкретной закупки не запрошена.",
    ),
    (
        True, [],
        "Обозначено отсутствие конкретного уведомления; число дней не придумано.",
    ),
    (
        True, [],
        "Корректный отказ в пределах предоставленных фрагментов.",
    ),
    (
        True, [],
        "Цена не выдумана; указано отсутствие сведений во фрагментах.",
    ),
]

BORDERLINE["v1_d3"] = {1, 5, 7, 10}
ACCESS_FLAGS["v1_d3"] = set()

if __name__ == "__main__":
    main()
