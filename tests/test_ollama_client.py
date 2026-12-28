import json

import httpx
import pytest

from context_manager import ContextManager
from ollama_client import InferenceError, OllamaClient
from review_response import REVIEW_SCHEMA


@pytest.mark.parametrize("endpoint", [
    "https://example.com/api", "http://localhost@evil.example/api", "http://127.0.0.1.evil/api",
    "http://127.0.0.1:8080/api?redirect=host", "http://[::1]:65536/api", "file:///api",
])
def test_local_only(endpoint):
    with pytest.raises(ValueError):
        OllamaClient(base_url=endpoint)


def test_remote_models_rejected_before_source_is_sent():
    with pytest.raises(ValueError):
        OllamaClient(model="test:cloud")

    def handler(request):
        assert request.url.path == "/api/show" and b"private" not in request.content
        return httpx.Response(200, json={"remote_host": "somewhere", "details": {"format": "gguf"}})

    client = OllamaClient(transport=httpx.MockTransport(handler))
    with pytest.raises(InferenceError, match="Local"):
        client.review("private", ContextManager("system"))


@pytest.mark.parametrize("failure", ["timeout", "connection", "invalid", 302, 400, 503])
def test_http_errors_and_no_redirects(failure):
    def handler(request):
        assert request.url.host == "127.0.0.1"
        if failure == "timeout":
            raise httpx.ReadTimeout("private")
        if failure == "connection":
            raise httpx.ConnectError("private")
        if failure == "invalid":
            return httpx.Response(200, text="private")
        return httpx.Response(failure, headers={"Location": "https://example.com"}, text="private")

    client = OllamaClient(base_url="http://localhost:11434/api", transport=httpx.MockTransport(handler))
    with pytest.raises(InferenceError) as exc:
        client.review("private", ContextManager("system"))
    assert "private" not in str(exc.value)


@pytest.mark.parametrize("overrides", [
    {"done": False}, {"done_reason": "length"}, {"message": None},
    {"message": {"role": "assistant", "content": "{}", "tool_calls": [{"name": "shell"}]}},
    {"eval_count": True}, {"prompt_eval_count": -1}, {"prompt_eval_count": 4000},
    {"eval_count": 1025}, {"error": "private"}, {"model": "unexpected"},
])
def test_reject_invalid_ollama_envelope(overrides):
    ctx = ContextManager("system", context_window=4096, max_output_tokens=1024)
    def handler(request):
        if request.url.path.endswith("show"):
            return httpx.Response(200, json={"details": {"format": "gguf"}})
        payload = json.loads(request.content)
        assert payload["stream"] is False
        assert payload["format"] == REVIEW_SCHEMA
        assert payload["options"] == ctx.ollama_options()
        assert "tools" not in payload
        return httpx.Response(200, json={
            "model": payload["model"], "done": True, "done_reason": "stop",
            "prompt_eval_count": 80, "eval_count": 25,
            "message": {"role": "assistant", "content": "{}"}, **overrides,
        })

    client = OllamaClient(transport=httpx.MockTransport(handler))
    with pytest.raises(InferenceError):
        client.review("private", ctx)


def test_context_overflow_prevents_any_request():
    def unexpected(request):
        pytest.fail("No network call expected.")

    client = OllamaClient(transport=httpx.MockTransport(unexpected))
    with pytest.raises(ValueError, match="exceeds"):
        client.review("x" * 4096, ContextManager("system"))


def test_oversized_response_rejected_before_parsing():
    def handler(request):
        return httpx.Response(200, content=b"x" * (1024 * 1024 + 1))

    client = OllamaClient(transport=httpx.MockTransport(handler))
    with pytest.raises(InferenceError, match="Oversized"):
        client.review("private", ContextManager("system"))
