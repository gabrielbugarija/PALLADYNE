"""Read local Git objects without checking them out or contacting remotes."""

from io import BytesIO
from itertools import islice
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

from models import CommitMetadata, RepositoryMetadata


class GitError(RuntimeError):
    """Git could not complete an inspection."""


class GitUnavailableError(GitError):
    """Git could not start or did not finish in time."""


class RevisionError(GitError):
    """The supplied identifier does not uniquely identify a local commit."""


class BranchDeletedError(GitError):
    """An all-zero head describes a deletion, with no new tree to review."""


def _validate_path(path: str) -> None:
    """Expect a repository-relative Git path, using forward slashes."""
    if "\0" in path or any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError("Expected a repository-relative file path.")
    if os.name == "nt" and ("\\" in path or ":" in path):
        raise ValueError("Use a repository-relative Git path with forward slashes.")


class GitClient:
    def __init__(self, repo: str | Path, *, timeout: float = 30) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Git timeout must be finite and positive.")
        self.timeout = timeout
        self.root_path = Path(repo).resolve()
        if not self.root_path.is_dir():
            raise GitError(f"Repository directory does not exist: {self.root_path}")

        # Resolve the executable before entering the target directory.
        executable = shutil.which("git")
        if not executable:
            raise GitUnavailableError("Git is not installed or is missing from PATH.")
        self._git = str(Path(executable).resolve())
        # Inherited hook/CI variables such as GIT_DIR must not redirect reads.
        self._env = {
            key: value for key, value in os.environ.items()
            if not key.startswith("GIT_") or key in {"GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"}
        }
        self._env.update(
            GIT_ATTR_NOSYSTEM="1",
            GIT_TERMINAL_PROMPT="0",
            GIT_ALLOW_PROTOCOL="",
            LC_ALL="C",
        )
        # Preserve the caller's explicit ownership exceptions (e.g. CI workspaces).
        self._safe_dirs: list[str] = []
        for i in range(int(os.environ.get("GIT_CONFIG_COUNT", "0"))):
            key = os.environ.get(f"GIT_CONFIG_KEY_{i}", "")
            directory = os.environ.get(f"GIT_CONFIG_VALUE_{i}")
            if key.lower() == "safe.directory" and directory is not None:
                self._safe_dirs.extend(["-c", f"safe.directory={directory}"])

        if self._run("rev-parse", "--is-inside-work-tree") != b"true\n":
            raise GitError(f"Not inside a Git worktree: {self.root_path}")
        root = self._run("rev-parse", "--show-toplevel").removesuffix(b"\n")
        self.root_path = Path(os.fsdecode(root))
        # Without -w, hash-object computes the native empty tree ID in memory.
        self._empty_tree = self._run("hash-object", "-t", "tree", "--stdin").decode().strip()
        self._null_sha = "0" * len(self._empty_tree)

    def _run(self, *args: str) -> bytes:
        command = [
            self._git, *self._safe_dirs, "--no-pager", "--no-optional-locks", "--no-lazy-fetch",
            "--no-replace-objects", "--literal-pathspecs",
            "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
            *args,
        ]
        try:
            result = subprocess.run(
                command, cwd=self.root_path, env=self._env, stdin=subprocess.DEVNULL,
                capture_output=True, timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitUnavailableError(f"Git timed out after {self.timeout}s.") from exc
        except OSError as exc:
            raise GitUnavailableError(f"Could not run Git: {exc}") from exc
        if result.returncode:
            detail = result.stderr.decode("utf-8", "replace").strip()
            raise GitError(f"Git exited with code {result.returncode}: {detail}")
        return result.stdout

    def resolve_commit(self, revision: str) -> str:
        """Accept only unambiguous hexadecimal object IDs, never refs or revsets."""
        if not re.fullmatch(r"[a-fA-F0-9]{4,64}", revision) or len(revision) > len(self._null_sha):
            raise RevisionError("Expected a full or abbreviated hexadecimal commit ID.")
        # Disambiguation avoids resolving a branch whose name looks like a SHA.
        matches = self._run("rev-parse", f"--disambiguate={revision.lower()}").splitlines()
        if len(matches) != 1:
            raise RevisionError(f"Missing or ambiguous local object: {revision}")
        sha = matches[0].decode("ascii")
        if self._run("cat-file", "-t", sha) != b"commit\n":
            raise RevisionError(f"Object is not a commit: {revision}")
        return sha

    def repository_metadata(self, base: str, head: str) -> RepositoryMetadata:
        """Keep the original all-zero push marker distinct from missing history."""
        if head == self._null_sha:
            raise BranchDeletedError("Branch deletion: the head ID is all zeros.")
        head_sha = self.resolve_commit(head)
        base_sha = base if base == self._null_sha else self.resolve_commit(base)
        branch = self._run("branch", "--show-current").removesuffix(b"\n")
        return RepositoryMetadata(
            name=self.root_path.name,
            root_path=str(self.root_path),
            branch=os.fsdecode(branch) or None,
            base_sha=base_sha,
            head_sha=head_sha,
            is_shallow=self._run("rev-parse", "--is-shallow-repository") == b"true\n",
        )

    def diff_tree(
        self, repository: RepositoryMetadata, context_lines: int = 3,
        policy_sha: str | None = None,
    ) -> bytes:
        """Return aligned raw records, numstat and patches for two resolved endpoints."""
        if type(context_lines) is not int or not 0 <= context_lines <= 2**31 - 1:
            raise ValueError("Context lines must be a non-negative 32-bit integer.")
        base, head = repository.base_sha, repository.head_sha
        for sha in (base, head, policy_sha if policy_sha is not None else base):
            if len(sha) != len(self._null_sha) or not re.fullmatch("[0-9a-f]+", sha):
                raise RevisionError("Expected resolved endpoint IDs.")
        if head == self._null_sha:
            raise BranchDeletedError("Branch deletion: the head ID is all zeros.")
        if base == self._null_sha:
            base = self._empty_tree
        return self._run(
            # Proposed attributes must not hide this push's text changes via -diff.
            f"--attr-source={policy_sha or base}", "-c", "diff.suppressBlankEmpty=false",
            "diff-tree", "-r", "--no-commit-id", "--raw", "--numstat", "-z",
            "--patch", f"--unified={context_lines}", "--no-color", "--no-relative",
            "--src-prefix=a/", "--dst-prefix=b/", "--no-ext-diff", "--no-textconv",
            "--submodule=short", "--ignore-submodules=none",
            "--find-renames", "--find-copies", "--find-copies-harder",
            base, head, "--",
        )

    def list_files(self, revision: str) -> list[str]:
        """List tracked paths at a commit without inspecting the working tree."""
        sha = self.resolve_commit(revision)
        paths = self._run("ls-tree", "-r", "-z", "--name-only", sha)
        return [os.fsdecode(path) for path in paths.split(b"\0") if path]

    def commit_metadata(self, revision: str) -> CommitMetadata:
        commits = self._history(revision, 1, None)
        if not commits:
            raise GitError("Missing commit metadata.")
        return commits[0]

    def file_history(self, revision: str, path: str, *, limit: int = 10) -> list[CommitMetadata]:
        """Return available commits touching this literal path, newest first."""
        _validate_path(path)
        if type(limit) is not int or not 1 <= limit <= 2**31 - 1:
            raise ValueError("History limit must be a positive 32-bit integer.")
        return self._history(revision, limit, path)

    def _history(self, revision: str, limit: int, path: str | None) -> list[CommitMetadata]:
        sha = self.resolve_commit(revision)
        selection = [sha, "--", path] if path else ["--no-walk", sha, "--"]
        output = self._run(
            "log", "--no-patch", "--no-notes", "--no-show-signature",
            "--no-ext-diff", "--no-textconv", "--encoding=UTF-8",
            f"--max-count={limit}", "-z", "--format=%H%x00%an%x00%aI%x00%B",
            *selection,
        )
        if not output:
            return []
        fields = output.removesuffix(b"\0").decode("utf-8", "surrogateescape").split("\0")
        if len(fields) % 4:
            raise GitError("Invalid commit metadata from Git.")
        return [CommitMetadata(*fields[i:i + 4]) for i in range(0, len(fields), 4)]

    def get_source(
        self, revision: str, path: str, *, start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read a blob or a one-based inclusive range, retaining original line endings."""
        _validate_path(path)
        for bound in (start_line, end_line):
            if bound is not None and (type(bound) is not int or bound < 1):
                raise ValueError("Line numbers must be positive integers.")
        sha = self.resolve_commit(revision)
        blob = self._run("cat-file", "blob", f"{sha}:{path}")
        if start_line is None and end_line is None:
            return blob.decode("utf-8", "surrogateescape")

        # Only LF separates Git lines. A bare CR is data.
        count = blob.count(b"\n") + int(bool(blob) and not blob.endswith(b"\n"))
        start = start_line or 1
        end = end_line if end_line is not None else count
        if not start <= end <= count:
            raise ValueError(f"Invalid line range for a file with {count} lines.")
        data = b"".join(islice(BytesIO(blob), start - 1, end))
        return data.decode("utf-8", "surrogateescape")
