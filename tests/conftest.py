"""Git fixtures confined to pytest temporary directories."""

import os
from pathlib import Path
import subprocess

import pytest


class Repository:
    def __init__(self, path: Path, object_format: str = "sha1"):
        self.path = path
        path.mkdir()
        self.git("init", "-b", "main", f"--object-format={object_format}")
        self.git("config", "user.name", "Test Author")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "core.autocrlf", "false")

    def git(self, *args: str, data: bytes = b"") -> str:
        result = subprocess.run(
            ["git", *args], cwd=self.path, input=data, capture_output=True,
            check=True, timeout=20,
        )
        return result.stdout.decode("utf-8").strip()

    def write(self, name: str, data: bytes) -> None:
        path = self.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def commit(self, message: str = "test", *, staged: bool = False) -> str:
        if not staged:
            self.git("add", "-A")
        self.git("commit", "-m", message)
        return self.git("rev-parse", "HEAD")


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))


@pytest.fixture
def repo(tmp_path, request):
    return Repository(tmp_path / "répo with spaces", getattr(request, "param", "sha1"))
