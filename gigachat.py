"""GigaChat как API-модель для демо: OAuth-токен обновляется автоматически.

Совместим с интерфейсом llm.ChatModel: атрибут model и метод complete(messages).
TLS серверов Сбера подписан CA Минцифры, поэтому нужен models/russian_trusted_ca_bundle.pem
(скачивается с gu-st.ru, см. README).
"""

import time
import uuid
from pathlib import Path

import requests

from llm import LLMError

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
API_BASE = "https://gigachat.devices.sberbank.ru/api/v1"
CA_BUNDLE = Path(__file__).resolve().parent / "models" / "russian_trusted_ca_bundle.pem"


def _verify():
    if not CA_BUNDLE.is_file():
        raise LLMError(
            "Нет models/russian_trusted_ca_bundle.pem — сертификата CA Минцифры для TLS GigaChat."
        )
    return str(CA_BUNDLE)


class GigaChatModel:
    def __init__(self, auth_key, scope="GIGACHAT_API_PERS", model="GigaChat"):
        self._auth_key = auth_key
        self._scope = scope
        self.model = model
        self._token = None
        self._expires_at = 0.0

    def _access_token(self, force=False):
        if not force and self._token and time.time() < self._expires_at - 60:
            return self._token
        try:
            response = requests.post(
                OAUTH_URL,
                headers={
                    "Authorization": f"Basic {self._auth_key}",
                    "RqUID": uuid.uuid4().hex,
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                },
                data={"scope": self._scope},
                timeout=(5, 30),
                verify=_verify(),
            )
        except requests.RequestException:
            raise LLMError("Не удалось подключиться к серверу токенов GigaChat.") from None
        if response.status_code == 401:
            raise LLMError("GigaChat отклонил Authorization-ключ. Проверьте GIGACHAT_AUTH_KEY и scope.")
        if not 200 <= response.status_code < 300:
            raise LLMError(f"Сервер токенов GigaChat вернул HTTP {response.status_code}.")
        try:
            payload = response.json()
            self._token = payload["access_token"]
            self._expires_at = float(payload["expires_at"]) / 1000
        except (ValueError, KeyError, TypeError):
            raise LLMError("Сервер токенов GigaChat вернул ответ в неожиданном формате.") from None
        return self._token

    def complete(self, messages):
        for attempt in (1, 2):
            token = self._access_token(force=attempt == 2)
            try:
                response = requests.post(
                    f"{API_BASE}/chat/completions",
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                    json={"model": self.model, "messages": messages, "stream": False},
                    timeout=(5, 120),
                    verify=_verify(),
                )
            except requests.Timeout:
                raise LLMError("GigaChat не ответила за отведённое время.") from None
            except requests.RequestException:
                raise LLMError("Не удалось подключиться к GigaChat.") from None
            if response.status_code == 401 and attempt == 1:
                continue
            break
        if not 200 <= response.status_code < 300:
            raise LLMError(f"GigaChat вернула HTTP {response.status_code}. Проверьте модель и доступ.")
        try:
            answer = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("GigaChat вернула ответ в неожиданном формате.") from None
        if not isinstance(answer, str) or not answer.strip():
            raise LLMError("GigaChat вернула пустой ответ.")
        return answer.strip()


def configured_gigachat(setting):
    auth_key = setting("GIGACHAT_AUTH_KEY")
    if not auth_key:
        raise LLMError("Укажите GIGACHAT_AUTH_KEY в настройках сервера.")
    scope = setting("GIGACHAT_SCOPE") or "GIGACHAT_API_PERS"
    model = setting("GIGACHAT_MODEL") or "GigaChat"
    return GigaChatModel(auth_key, scope, model)