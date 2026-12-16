"""Gemini provider retry behaviour: transient statuses retry with backoff,
permanent errors fail immediately, and the total attempt count is capped.

The original implementation made a single attempt, so a routine HTTP 429
(quota) always fell back to extractive generation in production.
"""

from __future__ import annotations

import pytest

from src.generation import llm_provider
from src.generation.llm_provider import GeminiProvider, LLMError


class _Resp:
    def __init__(self, status: int, headers=None, payload=None, text: str = ""):
        self.status_code = status
        self.headers = headers or {}
        self.text = text
        self.ok = status < 400
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no payload")
        return self._payload


_OK_PAYLOAD = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}


@pytest.fixture()
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(llm_provider.time, "sleep", lambda s: recorded.append(s))
    return recorded


def _provider() -> GeminiProvider:
    return GeminiProvider("test-key", "test-model", timeout=1.0)


def test_429_retries_then_succeeds(monkeypatch, sleeps) -> None:
    responses = [_Resp(429), _Resp(429), _Resp(200, payload=_OK_PAYLOAD)]
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_provider.requests, "post", fake_post)
    assert _provider().complete("sys", "user") == "ok"
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


def test_permanent_4xx_fails_immediately(monkeypatch, sleeps) -> None:
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return _Resp(401)

    monkeypatch.setattr(llm_provider.requests, "post", fake_post)
    with pytest.raises(LLMError, match="rejected the API key"):
        _provider().complete("sys", "user")
    assert len(calls) == 1
    assert sleeps == []


def test_exhausted_retries_raise_after_max_attempts(monkeypatch, sleeps) -> None:
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return _Resp(429)

    monkeypatch.setattr(llm_provider.requests, "post", fake_post)
    with pytest.raises(LLMError, match="429"):
        _provider().complete("sys", "user")
    assert len(calls) == GeminiProvider.MAX_ATTEMPTS
    assert len(sleeps) == GeminiProvider.MAX_ATTEMPTS - 1


def test_5xx_retries(monkeypatch, sleeps) -> None:
    responses = [_Resp(503), _Resp(200, payload=_OK_PAYLOAD)]
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_provider.requests, "post", fake_post)
    assert _provider().complete("sys", "user") == "ok"
    assert len(calls) == 2


def test_retry_after_header_is_honoured_within_cap(monkeypatch, sleeps) -> None:
    responses = [
        _Resp(429, headers={"Retry-After": "2"}),
        _Resp(200, payload=_OK_PAYLOAD),
    ]
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_provider.requests, "post", fake_post)
    _provider().complete("sys", "user")
    assert sleeps == [2.0]


def test_absurd_retry_after_falls_back_to_backoff(monkeypatch, sleeps) -> None:
    responses = [
        _Resp(429, headers={"Retry-After": "9999"}),
        _Resp(200, payload=_OK_PAYLOAD),
    ]
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm_provider.requests, "post", fake_post)
    _provider().complete("sys", "user")
    assert sleeps == [1.0]


def test_network_error_retries_then_raises(monkeypatch, sleeps) -> None:
    import requests as _requests

    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        raise _requests.ConnectionError("boom")

    monkeypatch.setattr(llm_provider.requests, "post", fake_post)
    with pytest.raises(LLMError, match="request failed"):
        _provider().complete("sys", "user")
    assert len(calls) == GeminiProvider.MAX_ATTEMPTS
    assert len(sleeps) == GeminiProvider.MAX_ATTEMPTS - 1
