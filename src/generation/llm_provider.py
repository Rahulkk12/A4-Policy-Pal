"""Configurable LLM providers.

Providers
---------
``gemini``      Google Gemini Developer API over plain HTTPS (no SDK needed).
``ollama``      Local Ollama server.
``extractive``  Evidence-only fallback that never pretends to be an LLM.

Selection order for ``LLM_PROVIDER=auto``: Gemini (if an API key is
configured) -> Ollama (if reachable) -> extractive.  The absence of a key must
never break document extraction, indexing or retrieval.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import requests

from src import config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when a provider fails (network, auth, rate limit, bad output)."""


class LLMProvider(ABC):
    name: str = "base"
    is_llm: bool = True

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Return the model's raw text response."""

    def describe(self) -> Dict:
        return {"provider": self.name, "is_llm": self.is_llm}


# --------------------------------------------------------------------------
# Google Gemini (Developer API, HTTPS)
# --------------------------------------------------------------------------
class GeminiProvider(LLMProvider):
    name = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta/models"
    # Transient failures worth retrying: rate limits and server errors.
    # 4xx such as 401/403/404 are permanent and fail immediately.
    RETRYABLE_STATUS = {429, 500, 502, 503, 504}
    MAX_ATTEMPTS = 3
    BACKOFF_SECONDS = (1.0, 2.0)  # delay before attempt 2 and attempt 3
    MAX_RETRY_AFTER = 10.0         # never honour a Retry-After beyond this

    def __init__(self, api_key: str, model: str, timeout: float = config.LLM_TIMEOUT):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not configured")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def _retry_delay(self, resp: Optional[requests.Response], attempt: int) -> float:
        """Backoff for the next attempt, honouring a sane Retry-After header."""
        if resp is not None:
            raw = (resp.headers or {}).get("Retry-After", "")
            try:
                seconds = float(raw)
            except (TypeError, ValueError):
                seconds = -1.0
            if 0 <= seconds <= self.MAX_RETRY_AFTER:
                return seconds
        return self.BACKOFF_SECONDS[attempt]

    def complete(self, system: str, user: str) -> str:
        url = f"{self.BASE}/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 2048,
                "responseMimeType": "application/json",
            },
        }
        resp: Optional[requests.Response] = None
        for attempt in range(self.MAX_ATTEMPTS):
            try:
                resp = requests.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": self.api_key,
                    },
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                if attempt >= self.MAX_ATTEMPTS - 1:
                    raise LLMError(f"Gemini request failed: {exc}") from exc
                delay = self.BACKOFF_SECONDS[attempt]
                logger.warning(
                    "Gemini request failed (%s); retrying in %.1fs (%d/%d)",
                    exc, delay, attempt + 2, self.MAX_ATTEMPTS,
                )
                time.sleep(delay)
                continue
            if resp.status_code in self.RETRYABLE_STATUS and attempt < self.MAX_ATTEMPTS - 1:
                delay = self._retry_delay(resp, attempt)
                logger.warning(
                    "Gemini HTTP %d; retrying in %.1fs (%d/%d)",
                    resp.status_code, delay, attempt + 2, self.MAX_ATTEMPTS,
                )
                time.sleep(delay)
                continue
            break

        if resp is None:  # pragma: no cover - loop always produces a resp or raises
            raise LLMError("Gemini request failed: no response")

        if resp.status_code == 429:
            raise LLMError(
                f"Gemini rate limit exceeded (HTTP 429) after {self.MAX_ATTEMPTS} attempts"
            )
        if resp.status_code in (401, 403):
            raise LLMError("Gemini rejected the API key (HTTP %d)" % resp.status_code)
        if resp.status_code == 404:
            raise LLMError(
                f"Gemini model '{self.model}' not found (HTTP 404) - "
                "set GEMINI_MODEL to a currently available model id"
            )
        if not resp.ok:
            raise LLMError(f"Gemini error HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected Gemini response: {json.dumps(data)[:300]}") from exc
        if not text.strip():
            raise LLMError("Gemini returned an empty response")
        return text


# --------------------------------------------------------------------------
# Ollama (local)
# --------------------------------------------------------------------------
class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str = config.OLLAMA_BASE_URL,
        model: str = config.OLLAMA_MODEL,
        timeout: float = config.LLM_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    @classmethod
    def is_reachable(cls, base_url: str = config.OLLAMA_BASE_URL, timeout: float = 3.0) -> bool:
        try:
            r = requests.get(base_url.rstrip("/") + "/api/tags", timeout=timeout)
            return r.ok
        except requests.RequestException:
            return False

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        try:
            resp = requests.post(
                self.base_url + "/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        if not resp.ok:
            raise LLMError(f"Ollama error HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        text = (data.get("message") or {}).get("content", "")
        if not text.strip():
            raise LLMError("Ollama returned an empty response")
        return text


# --------------------------------------------------------------------------
# Extractive fallback (never presented as an LLM)
# --------------------------------------------------------------------------
class ExtractiveProvider(LLMProvider):
    """Returns the most relevant verbatim evidence sentences.

    This is **not** a language model.  Answers produced by this provider are
    labelled ``extractive`` in the UI so that nobody mistakes them for
    generated text.
    """

    name = "extractive"
    is_llm = False

    def complete(self, system: str, user: str) -> str:
        # The generator builds the extractive payload itself; this method only
        # exists so the provider satisfies the same interface.
        return json.dumps({"status": "extractive_unavailable"})


def _resolve_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    secrets = config.read_streamlit_secrets()
    return secrets.get("GEMINI_API_KEY", "").strip()


def get_provider(preferred: Optional[str] = None) -> LLMProvider:
    """Resolve the provider according to ``LLM_PROVIDER`` (default ``auto``)."""
    choice = (preferred or config.LLM_PROVIDER or "auto").lower()

    if choice == "gemini":
        return GeminiProvider(_resolve_api_key(), os.getenv("GEMINI_MODEL", config.GEMINI_MODEL))
    if choice == "ollama":
        return OllamaProvider()
    if choice == "extractive":
        return ExtractiveProvider()

    # auto
    key = _resolve_api_key()
    if key:
        try:
            provider = GeminiProvider(key, os.getenv("GEMINI_MODEL", config.GEMINI_MODEL))
            logger.info("LLM provider: gemini (%s)", provider.model)
            return provider
        except LLMError as exc:  # pragma: no cover - defensive
            logger.warning("Gemini unavailable: %s", exc)
    if OllamaProvider.is_reachable():
        logger.info("LLM provider: ollama (%s)", config.OLLAMA_MODEL)
        return OllamaProvider()
    logger.info("LLM provider: extractive fallback (no external LLM configured)")
    return ExtractiveProvider()


def provider_status() -> Dict:
    """Non-secret description of the configured providers (for the UI)."""
    key_present = bool(_resolve_api_key())
    return {
        "gemini_key_configured": key_present,
        "gemini_model": os.getenv("GEMINI_MODEL", config.GEMINI_MODEL),
        "ollama_reachable": OllamaProvider.is_reachable(),
        "ollama_model": config.OLLAMA_MODEL,
        "resolved": get_provider().name,
        "llm_provider_env": config.LLM_PROVIDER,
    }
