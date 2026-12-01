from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChatModel:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)

    def complete(self, messages):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={"model": self.model, "messages": messages, "stream": False},
                timeout=(5, 120),
                allow_redirects=False,
            )
        except requests.Timeout:
            raise LLMError("Модель не ответила за отведённое время.") from None
        except requests.RequestException:
            raise LLMError("Не удалось подключиться к выбранной модели.") from None

        if not 200 <= response.status_code < 300:
            raise LLMError(f"Сервер модели вернул HTTP {response.status_code}. Проверьте адрес, модель и доступ.")
        try:
            answer = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("API модели вернул ответ в неожиданном формате.") from None
        if not isinstance(answer, str) or not answer.strip():
            raise LLMError("Модель вернула пустой ответ.")
        return answer.strip()


def configured_model(mode, setting):
    if mode == "gigachat":
        from gigachat import configured_gigachat

        return configured_gigachat(setting)
    if mode == "ollama":
        model = setting("QA_OLLAMA_MODEL")
        base_url = setting("QA_OLLAMA_BASE_URL") or "http://127.0.0.1:11434/v1"
        if not model:
            raise LLMError("Укажите QA_OLLAMA_MODEL в настройках сервера.")
        api_key = ""
        schemes = {"http", "https"}
    else:
        model = setting("QA_API_MODEL")
        base_url = setting("QA_API_BASE_URL")
        api_key = setting("QA_API_KEY")
        if not all((model, base_url, api_key)):
            raise LLMError("Укажите QA_API_MODEL, QA_API_BASE_URL и QA_API_KEY в настройках сервера.")
        schemes = {"https"}

    try:
        url = urlsplit(base_url)
        valid = url.scheme in schemes and url.hostname and not (url.username or url.password or url.query or url.fragment)
    except ValueError:
        valid = False
    if not valid:
        raise LLMError("Проверьте базовый URL модели. Для API нужен HTTPS без параметров и учётных данных в адресе.")
    return ChatModel(base_url.rstrip("/"), model, api_key)
