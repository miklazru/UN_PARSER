import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def atomic_write(path, write, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if "b" in mode else {"encoding": "utf-8", "newline": "\n"}
    with NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open(mode, **options) as stream:
            write(stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_jsonl(path, records):
    def write(stream):
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    atomic_write(path, write)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def page_text(page):
    text = unicodedata.normalize("NFKC", page.extract_text())
    text = text.replace("\u00ad", "").replace("\x00", "")
    return re.sub(r"[^\S\n]+", " ", text).strip()


def extract(data=DATA, allow_partial=False):
    documents_by_id = json.loads((ROOT / "documents.json").read_text(encoding="utf-8"))
    sources = [{"doc_id": doc_id, **document} for doc_id, document in documents_by_id.items()]
    pages, documents = [], []
    missing = [
        source["doc_id"] for source in sources
        if not (data / "pdfs" / f"{source['doc_id']}.pdf").is_file()
    ]
    if missing and not allow_partial:
        raise FileNotFoundError(f"Отсутствуют исходные PDF: {', '.join(missing)}")

    for source in sources:
        doc_id = source["doc_id"]
        if doc_id in missing:
            documents.append({**source, "pdf_pages": None})
            continue
        path = data / "pdfs" / f"{doc_id}.pdf"
        reader = PdfReader(path)
        expected = source.get("pdf_pages")
        if expected is not None and len(reader.pages) != expected:
            raise ValueError(f"{path.name}: ожидалось {expected} страниц, получено {len(reader.pages)}")
        empty = []
        for number, page in enumerate(reader.pages, start=1):
            text = page_text(page)
            if not text:
                empty.append(number)
            pages.append({
                "doc_id": doc_id,
                "pdf_page": number,
                "pdf_url": f"{source['url']}#page={number}",
                "local_pdf": f"pdfs/{doc_id}.pdf",
                "text": text,
            })
        documents.append({
            **source,
            "pdf_pages": len(reader.pages),
            "empty_pdf_pages": empty,
            "sha256": sha256(path),
        })

    if not pages:
        raise ValueError("Нет PDF для извлечения")
    write_jsonl(data / "pages.jsonl", pages)
    atomic_write(
        data / "manifest.json",
        lambda stream: json.dump(
            {"documents": documents, "total_pdf_pages": len(pages), "missing": missing},
            stream, ensure_ascii=False, indent=2,
        ),
    )
    return documents
