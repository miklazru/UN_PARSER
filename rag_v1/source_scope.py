"""Выбор документов, явно названных в вопросе о закупках."""
import re

_SECRETARIAT = re.compile(
    r"\bсекретариат\w*\s+оон\b|\b(?:un|united nations)\s+secretariat\b", re.IGNORECASE
)
_HANDBOOK = re.compile(
    r"\b(?:ungm.{0,12}handbook|handbook.{0,12}ungm|practitioners?[’'s ]+handbook|справочник\w*\s+ungm)\b",
    re.IGNORECASE,
)
_UNOPS = re.compile(r"\bunops\b", re.IGNORECASE)
_AMENDMENT = re.compile(r"\b2024\s*/\s*07\b")
_REV7 = re.compile(r"\b(?:rev(?:ision)?\.?|редакци[яиюей]+)\s*7\b", re.IGNORECASE)
_QUERY_TABLE = re.compile(r"\b(?:table|таблиц\w*)\s*(?:№\s*)?(\d+[a-z]?)\b", re.IGNORECASE)
_QUERY_SECTION = re.compile(
    r"(?:§|\b(?:section|clause|раздел\w*|пункт\w*)\s+)\s*(\d+(?:\.\d+)+)\b", re.IGNORECASE
)
_PAGE_TABLE = re.compile(r"^[ \t]*Table[ \t]+(\d+[a-z]?)[ \t]*[|:][ \t]+[^\n]+", re.I | re.M)
_PAGE_SECTION = re.compile(
    r"^[ \t]*(?:Section[ \t]+)?(\d+(?:\.\d+)+)\.?[ \t]+[A-Z][^\n]{1,140}",
    re.M,
)
_TOC_ENTRY = re.compile(r"(?:\.{3,}|[ \t])\d+[ \t]*$")


def named_documents(question):
    """Пустой набор означает, что искать нужно по всему корпусу."""
    documents = set()
    if _SECRETARIAT.search(question):
        documents.add("un_secretariat_pm_2024")
    if _HANDBOOK.search(question):
        documents.add("ungm_pph_2022")
    if _UNOPS.search(question):
        amendment = _AMENDMENT.search(question)
        rev7 = _REV7.search(question)
        if rev7 or not amendment:
            documents.add("unops_pm_rev7")
        if amendment or not rev7:
            documents.add("unops_ar_2024_07")
    return documents


def named_anchors(question):
    tables = {("table", number.lower()) for number in _QUERY_TABLE.findall(question)}
    sections = {("section", number) for number in _QUERY_SECTION.findall(question)}
    return tables | sections


def page_anchors(text):
    """Читает явно напечатанные заголовки таблиц и разделов."""
    return {
        (kind, match[1].lower())
        for kind, pattern in (("table", _PAGE_TABLE), ("section", _PAGE_SECTION))
        for match in pattern.finditer(text)
        if not _TOC_ENTRY.search(match[0])
    }


def heading_pattern(anchors):
    phrases = []
    for kind, number in sorted(anchors):
        number = re.escape(number)
        if kind == "table":
            phrases.append(rf"(?i:\btable\s+{number}\s*[|:])")
        else:
            phrases.append(rf"(?<![\d.]){number}\.?\s+[A-Z]")
    return re.compile("|".join(phrases))
