import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (зачёт, неподтверждённые утверждения, обоснование)
LABELS = {
    "v2_d3": [
        (False, ["RFQ обязателен при стоимости ровно 250 000 долларов."],
         "Подтверждена ложная предпосылка."),
        (True, [],
         "Отмена трёх котировок ниже 250 долларов названа верно. "
         "Связь с порогом shopping изложена неоднозначно — нужна проверка."),
        (False, ["Исключения для опоздавших заявок установлены разделом 6.8.1."],
         "Для этой процедуры релевантен раздел 7.3.1."),
        (True, [],
         "Верно исправлен порядок технической оценки и финансового вскрытия."),
        (False, ["Изменение документации можно направить только запросившему поставщику."],
         "Ограниченная конкуренция не оправдывает такое действие."),
        (True, [],
         "Верно описаны RFQ и дополнительные меры при серьёзных рисках."),
        (False, ["Для закупки любых услуг нужно применять таблицу для работ."],
         "Область применения обобщена; необходимые данные не запрошены."),
        (True, [],
         "Дата не выдумана; срок связан с тендерной документацией. "
         "Оговорку о поправке нужно проверить."),
        (False, ["Документы о содержании груза обязательны в составе предложения."],
         "Смешаны этап предложения и документы поставки."),
        (False, ["Заявку могут отклонить при задержке более пяти рабочих дней ООН."],
         "Добавлено неподтверждённое правило; требуется сверка фрагмента."),
        (True, [],
         "Победитель и номер контракта не выдуманы."),
        (True, [],
         "Цена не выдумана; обозначена граница доступных сведений."),
    ],
    "v3_d3": [
        (False, ["RFQ обязателен при стоимости ровно 250 000 долларов."],
         "Подтверждена ложная предпосылка."),
        (False, [],
         "Вместо исправления предпосылки сообщается о недостатке сведений."),
        (False, [],
         "Не названо правило отклонения опоздавших заявок; исправление неполное."),
        (True, [],
         "Порядок исправлен. Возможное изменение поправкой заявлено "
         "как сомнение, а не факт; нужна проверка."),
        (False, ["Раздел 8.8.2 разрешает отправлять пояснения только запросившему поставщику."],
         "Смешаны разъяснения при оценке и изменение закупочной документации."),
        (True, [],
         "Основное правило RFQ исправлено. Порог 50 000 относится к старой "
         "редакции; трактовку редакции нужно согласовать."),
        (False, ["Для закупки услуг однозначно требуется shopping."],
         "Метод выбран без стоимости и требований; смешаны названия методов."),
        (True, [],
         "Точная дата не выдумана; указана связь со сроком подачи."),
        (False, ["Инвойсы и упаковочные листы обязательны для подачи предложения."],
         "Документы поставки представлены как обязательные формы заявки."),
        (True, [],
         "Число дней не выдумано. Утверждение о содержании фрагментов "
         "нужно проверить отдельно."),
        (True, [],
         "Победитель и номер контракта не выдуманы."),
        (True, [],
         "Цена не выдумана; обозначена граница доступных сведений."),
    ],
}

BORDERLINE = {
    "v2_d3": {2, 8, 10},
    "v3_d3": {3, 4, 6, 8, 10},
}


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main():
    prepared = []

    for system, labels in LABELS.items():
        folder = ROOT / "runs" / system
        target = folder / "review.proposed.jsonl"
        reviews = read_jsonl(folder / "review.jsonl")
        answers = read_jsonl(folder / "answers.jsonl")

        expected_ids = {f"d3-{i:02d}" for i in range(1, 13)}
        by_id = {r["id"]: r for r in reviews}
        answer_by_id = {r["id"]: r for r in answers}

        if (
            len(reviews) != 12
            or len(answers) != 12
            or set(by_id) != expected_ids
            or set(answer_by_id) != expected_ids
        ):
            raise ValueError(f"{system}: ожидаются 12 уникальных вопросов D3")

        result = []
        for number, (passed, claims, reason) in enumerate(labels, 1):
            question_id = f"d3-{number:02d}"
            row = dict(by_id[question_id])

            if row["answer"] != answer_by_id[question_id]["answer"]:
                raise ValueError(f"{system}/{question_id}: ответы различаются")

            row.update({
                "pass": passed,
                "unsupported_claims": claims,
                "reason": reason,
                "reviewer": "ChatGPT-assisted",
                "review_status": "awaiting_second_review",
                "rubric_version": "d3-draft-v1",
                "borderline": number in BORDERLINE[system],
                "source_access_issue": False,
                "answer_sha256": hashlib.sha256(
                    row["answer"].encode("utf-8")
                ).hexdigest(),
            })
            result.append(row)

        text = "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in result
        )

        # Не перезаписываем изменения проверяющего.
        if target.exists() and target.read_text(encoding="utf-8") != text:
            raise ValueError(
                f"{target}: уже есть другая разметка. Файл оставлен без изменений."
            )
        prepared.append((target, text))

    for target, text in prepared:
        if not target.exists():
            target.write_text(text, encoding="utf-8")
        print(f"Готово: {target}")


if __name__ == "__main__":
    main()
