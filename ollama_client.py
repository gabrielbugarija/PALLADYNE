"""Synchronous loopback-only Ollama transport. No tools, redirects or HTTP proxies."""

import math
import re

import httpx

from config import BASE_URL, MODEL, REQUEST_TIMEOUT
from context_manager import ContextManager
from review_response import REVIEW_SCHEMA, parse_object


class InferenceError(RuntimeError):
    """Only fixed diagnostic strings may reach the persistent report."""

    def __init__(self, reason: str, prompt: int | None = None, output: int | None = None):
        super().__init__(reason)
        self.prompt = prompt
        self.output = output


class OllamaClient:
    def __init__(
        self, *, base_url: str = BASE_URL, model: str = MODEL,
        timeout: float = REQUEST_TIMEOUT, transport: httpx.BaseTransport | None = None,
    ):
        match = re.fullmatch(
            r"(https?)://(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?/api/?",
            base_url,
        )
        if not match or (match[3] and not 1 <= int(match[3]) <= 65535):
            raise ValueError("Ollama requires a loopback /api URL.")
        if (not re.fullmatch(r"[\w./-]+(?::[\w.-]+)?", model, re.ASCII)
                or "cloud" in model.casefold()):
            raise ValueError("Expected a local Ollama model.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid Ollama timeout.")
        self.base_url = base_url.rstrip("/").replace("://localhost", "://127.0.0.1")
        self.model = model
        self.timeout = timeout
        self._transport = transport
        self._checked_model: str | None = None

    def _request(self, endpoint: str, payload: dict | None = None) -> dict:
        try:
            with httpx.Client(
                transport=self._transport, trust_env=False, follow_redirects=False,
                timeout=self.timeout,
            ) as client:
                url = f"{self.base_url}/{endpoint}"
                method = "GET" if payload is None else "POST"
                with client.stream(method, url, json=payload) as response:
                    response.raise_for_status()
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        if len(body) + len(chunk) > 1024 * 1024:
                            raise InferenceError("Oversized Ollama response")
                        body.extend(chunk)
                result = parse_object(bytes(body))
        except httpx.TimeoutException as exc:
            raise InferenceError("Ollama timeout") from exc
        except httpx.HTTPStatusError as exc:
            raise InferenceError(f"Ollama HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise InferenceError("Ollama unavailable") from exc
        except ValueError as exc:
            raise InferenceError("Invalid Ollama JSON") from exc
        if "error" in result:
            raise InferenceError("Ollama returned an error")
        return result

    def version(self) -> str:
        value = self._request("version").get("version")
        if not isinstance(value, str):
            raise InferenceError("Invalid Ollama version")
        return value

    def chat(self, messages: list[dict], options: dict, *, structured: bool = False) -> dict:
        # A local endpoint can also serve a cloud-backed model. Check before sending data.
        if self._checked_model != self.model:
            info = self._request("show", {"model": self.model})
            details = info.get("details")
            if (not isinstance(details, dict) or details.get("format") != "gguf"
                    or info.get("remote_host") or info.get("remote_model")):
                raise InferenceError("Local GGUF model required")
            self._checked_model = self.model

        payload = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if structured:
            payload["format"] = REVIEW_SCHEMA
        result = self._request("chat", payload)
        prompt, output = result.get("prompt_eval_count"), result.get("eval_count")
        if type(prompt) is not int or type(output) is not int or prompt <= 0 or output <= 0:
            raise InferenceError("Invalid Ollama usage metrics")
        if result.get("done") is not True or result.get("done_reason") != "stop":
            raise InferenceError("Incomplete generation", prompt, output)
        if result.get("model") not in (self.model, self.model + ":latest"):
            raise InferenceError("Unexpected Ollama model", prompt, output)
        message = result.get("message")
        if (not isinstance(message, dict) or message.get("role") != "assistant"
                or message.get("tool_calls") or not isinstance(message.get("content"), str)
                or not message["content"].strip()):
            raise InferenceError("Invalid assistant message", prompt, output)
        if structured and (prompt > options["num_ctx"] - options["num_predict"]
                           or output > options["num_predict"]):
            raise InferenceError("Reported context overflow", prompt, output)
        if not structured:
            for key in ("eval_duration", "prompt_eval_duration", "load_duration", "total_duration"):
                if type(result.get(key)) is not int or result[key] < 0:
                    raise InferenceError("Invalid Ollama timings", prompt, output)
        return result

    def review(self, text: str, ctx: ContextManager) -> dict:
        return self.chat(ctx.messages(text), ctx.ollama_options(), structured=True)
