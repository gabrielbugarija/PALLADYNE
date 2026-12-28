import os
import subprocess
import sys
from pathlib import Path


def test_experimental_chat_and_context_respect_environment():
    # A separate interpreter ensures the overrides precede config's first import.
    subprocess.run(
        [
            sys.executable, "-B", "-c",
            """
import main
from context_manager import ContextManager

assert main.BASE_URL == "http://127.0.0.1:1234/api"
assert main.MODEL == "test-model"
assert ContextManager("a", context_window=32, max_output_tokens=10).remaining("") == 4
""",
        ],
        env={
            **os.environ,
            "OLLAMA_BASE_URL": "http://127.0.0.1:1234/api",
            "OLLAMA_MODEL": "test-model",
            "OVERHEAD_TOKENS": "17",
        },
        cwd=Path(__file__).parents[1],
        check=True,
    )
