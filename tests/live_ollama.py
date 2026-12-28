"""Manual only. No target repository files are used by the live smoke test."""

import os

import pytest

from context_manager import ContextManager
from models import FilePart, ReviewBatch
from ollama_client import OllamaClient
from review_response import SYSTEM_PROMPT, parse_review


@pytest.mark.skipif(os.environ.get("PALLADYNE_LIVE") != "1", reason="Live inference disabled")
def test_local_ollama_review():
    ctx = ContextManager(SYSTEM_PROMPT)
    part = FilePart("example.py", "@@ -1 +1 @@\n-x = 1\n+x = 2\n", "File: example.py\nDiff:\n")
    text = part.prefix + part.diff
    batch = ReviewBatch((part,), text, ctx.remaining(text))
    response = OllamaClient().review(text, ctx)
    parse_review(response["message"]["content"], batch, {part.path})
    assert response["prompt_eval_count"] > 0
