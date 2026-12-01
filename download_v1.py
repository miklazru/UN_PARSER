import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def download(url, target, pdf=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"Уже есть: {target.name}")
        return

    temporary = target.with_suffix(target.suffix + ".part")
    print(f"Скачиваю: {target.name}", flush=True)

    try:
        request = Request(url, headers={"User-Agent": "UN-QA-course-project"})
        with urlopen(request, timeout=180) as response:
            with temporary.open("wb") as file:
                while chunk := response.read(1024 * 1024):
                    file.write(chunk)

        if temporary.stat().st_size == 0:
            raise ValueError("Скачан пустой файл")

        if pdf:
            with temporary.open("rb") as file:
                if not file.read(1024).lstrip().startswith(b"%PDF-"):
                    raise ValueError("Сервер вернул не PDF")

        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


documents = json.loads(
    (ROOT / "documents.json").read_text(encoding="utf-8")
)

for doc_id, document in documents.items():
    download(
        document["url"],
        ROOT / "data" / "pdfs" / f"{doc_id}.pdf",
        pdf=True,
    )

base = (
    "https://huggingface.co/intfloat/multilingual-e5-small"
    f"/resolve/{REVISION}"
)
model_dir = ROOT / "models" / "multilingual-e5-small"

download(f"{base}/tokenizer.json", model_dir / "tokenizer.json")
download(f"{base}/onnx/model.onnx", model_dir / "model.onnx")

print("PDF и модель поиска скачаны.")