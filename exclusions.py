"""Mandatory review exclusions, independent of Git ignore rules and customer policy."""

from fnmatch import fnmatchcase

from models import ChangeType, FileChange


_ENVIRONMENTS = {".venv", "venv", "env", ".tox", ".nox", "node_modules"}
_CACHES = {
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache",
    ".hypothesis", "htmlcov",
}
_SENSITIVE = {
    ".git", ".ssh", ".aws", ".gnupg", ".npmrc", ".pypirc", ".netrc",
    "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "credentials", "credentials.json",
    "secrets", "secrets.json", "secrets.yml", "secrets.yaml",
}


def mandatory_exclusion(path: str) -> str | None:
    for component in path.replace("\\", "/").casefold().split("/"):
        name = component.rstrip(" .")
        if name in _ENVIRONMENTS or name.startswith(".venv-"):
            return "Dependency or virtual environment"
        if (name in _CACHES or name.endswith((".pyc", ".pyo", ".pyd"))
                or name == ".coverage" or name.startswith(".coverage.")):
            return "Cache or compiled artifact"
        if name != ".env.example" and (name.endswith(".env") or name.startswith(".env.")):
            return "Environment file"
        if name in _SENSITIVE or name.endswith((".key", ".pem", ".p12", ".pfx")):
            return "Credential or private key"
    return None


def exclusion_reason(
    change: FileChange, extra: tuple[str, ...] = (), *, source: str = "base",
) -> str | None:
    if change.status in (ChangeType.RENAMED, ChangeType.COPIED) and not change.old_path:
        return "Missing original path"
    paths = (change.path, change.old_path) if change.old_path else (change.path,)
    for path in paths:
        if reason := mandatory_exclusion(path):
            return reason
    if change.skip_reason or change.is_binary:
        return change.skip_reason or "Binary file"
    if any(fnmatchcase(path, pattern) for path in paths for pattern in extra):
        return f"Excluded by {source} configuration"
    return None
