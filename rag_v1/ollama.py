import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_MODEL = "qwen2.5:7b"
CONTEXT_WINDOW = 4096


def chat(messages, *, options, timeout, response_format=None):
    base_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    payload = {
        "model": os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": CONTEXT_WINDOW, **options},
    }
    if response_format is not None:
        payload["format"] = response_format
    request = Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        details = exc.read().decode(errors="replace")
        raise RuntimeError(f"Ollama вернула HTTP {exc.code}: {details}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Ollama недоступна на {base_url}: {exc}") from exc
    try:
        if result.get("done_reason") == "length":
            raise RuntimeError("Ответ Ollama достиг ограничения длины")
        return result["message"]["content"].strip()
    except (AttributeError, KeyError, TypeError) as exc:
        raise RuntimeError("Ollama вернула ответ не по формату") from exc
