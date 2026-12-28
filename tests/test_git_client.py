from dataclasses import asdict
import json
from pathlib import Path
import subprocess

import pytest

from change_detector import ChangeDetector
from git_client import BranchDeletedError, GitClient, GitError, RevisionError


def test_metadata_history_and_detached_head(repo, monkeypatch):
    path = "src/[λ] example.txt"
    repo.write(path, b"first")
    first = repo.commit("title\n\nbody")
    repo.write("src/λ example.txt", b"unrelated")
    repo.commit()
    repo.write(path, b"second")
    last = repo.commit()
    monkeypatch.setenv("GIT_DIR", "bogus")
    client = GitClient(repo.path / "src")
    metadata = client.repository_metadata(first[:12].upper(), last[:10])
    assert Path(metadata.root_path) == repo.path
    assert metadata.name == repo.path.name
    assert metadata.branch == "main"
    assert (metadata.base_sha, metadata.head_sha) == (first, last)
    assert not metadata.is_shallow
    assert "message" not in json.loads(json.dumps(asdict(metadata)))
    commits = client.file_history(last, path)
    assert [c.sha for c in commits] == [last, first]
    assert client.file_history(last, path, limit=1) == commits[:1]
    assert client.file_history(last, "missing") == []
    with pytest.raises(ValueError):
        client.file_history(last, path, limit=0)
    commit = client.commit_metadata(first)
    assert commit == commits[-1]
    assert commit.author == "Test Author"
    assert "T" in commit.timestamp
    assert json.loads(json.dumps(asdict(commit)))["message"] == "title\n\nbody\n"

    monkeypatch.delenv("GIT_DIR")
    repo.git("checkout", "--detach", last)
    assert client.repository_metadata(first, last).branch is None


def test_not_a_worktree(tmp_path):
    with pytest.raises(GitError):
        GitClient(tmp_path / "missing")
    with pytest.raises(GitError):
        GitClient(tmp_path)
    subprocess.run(["git", "init", "--bare", str(tmp_path)], check=True)
    with pytest.raises(GitError, match="worktree"):
        GitClient(tmp_path)


def test_missing_git(tmp_path, monkeypatch):
    monkeypatch.setattr("git_client.shutil.which", lambda _: None)
    with pytest.raises(GitError, match="not installed"):
        GitClient(tmp_path)


def test_timeout(tmp_path, monkeypatch):
    def time_out(command, **kwargs):
        assert kwargs["timeout"] == 2.5
        raise subprocess.TimeoutExpired(command, 2.5)

    monkeypatch.setattr(subprocess, "run", time_out)
    with pytest.raises(GitError, match="timed out"):
        GitClient(tmp_path, timeout=2.5)
    for invalid in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            GitClient(tmp_path, timeout=invalid)


def test_invalid_missing_and_non_commit_revisions(repo):
    repo.write("file", b"one")
    head = repo.commit()
    client = GitClient(repo.path)
    repo.git("branch", "deadc0de")
    for bad in ["--help", "HEAD~1", "abc", "", "a" * 41, "deadc0de",
                "0" * 39, "1" * 40, repo.git("rev-parse", "HEAD:file")]:
        with pytest.raises(RevisionError):
            client.repository_metadata(bad, head)
    with pytest.raises(BranchDeletedError, match="deletion"):
        client.repository_metadata(head, "0" * 40)


def test_shallow_history_is_never_an_initial_push(repo, tmp_path):
    repo.write("file", b"one")
    base = repo.commit()
    repo.write("file", b"two")
    head = repo.commit()
    shallow = tmp_path / "shallow"
    repo.git("clone", "--depth=1", "--no-local", str(repo.path), str(shallow))
    client = GitClient(shallow)
    assert client.repository_metadata(head, head).is_shallow
    with pytest.raises(RevisionError, match="Missing"):
        ChangeDetector(client, base, head)
    assert [c.sha for c in client.file_history(head, "file")] == [head]


def test_partial_clone_does_not_fetch_missing_blobs(repo, tmp_path):
    repo.write("file", b"one")
    base = repo.commit()
    repo.write("file", b"two")
    head = repo.commit()
    repo.git("config", "uploadpack.allowFilter", "true")
    partial = tmp_path / "partial"
    repo.git("clone", "--no-local", "--no-checkout", "--filter=blob:none",
             str(repo.path), str(partial))
    client = GitClient(partial)
    objects = partial / ".git" / "objects"
    before = set(objects.rglob("*"))
    with pytest.raises(GitError):
        ChangeDetector(client, base, head).detect_changes()
    with pytest.raises(GitError):
        client.get_source(head, "file")
    assert set(objects.rglob("*")) == before


def test_source_from_both_endpoints_and_unchanged_files(repo):
    repo.write("-dep [1]", b"one\r\ntwo\rthree\nfour")
    repo.write("changed", b"base\n")
    base = repo.commit()
    repo.write("changed", b"head\n")
    head = repo.commit()
    client = GitClient(repo.path)
    assert client.get_source(base, "changed") == "base\n"
    assert client.get_source(head, "changed", end_line=1) == "head\n"
    assert client.get_source(head, "-dep [1]", start_line=2) == "two\rthree\nfour"
    assert client.get_source(base, "-dep [1]", start_line=1, end_line=2) == "one\r\ntwo\rthree\n"
    with pytest.raises(GitError):
        client.get_source(head, "absent")
    for start, end in [(0, 1), (-1, 1), (2, 1), (1, 2), (True, 1)]:
        with pytest.raises(ValueError):
            client.get_source(head, "changed", start_line=start, end_line=end)
    for path in ["", "/tmp/file", "../file", "a/../file", "file\0"]:
        with pytest.raises(ValueError):
            client.get_source(head, path)


def test_read_only_dirty_tree_and_disabled_helpers(repo):
    repo.write("file", b"base\n")
    repo.write(".gitattributes", b"file diff=custom\n")
    base = repo.commit()
    repo.write("file", b"head\n")
    head = repo.commit()
    repo.write("file", b"staged")
    repo.write(".gitattributes", b"file -diff\n")
    repo.git("add", "file", ".gitattributes")
    repo.write("file", b"unstaged")
    repo.write("untracked", b"other")
    repo.git("config", "diff.custom.textconv", "missing-textconv")
    repo.git("config", "diff.external", "missing-diff")
    repo.git("config", "core.fsmonitor", "missing-monitor")

    def snapshot():
        return {p.relative_to(repo.path): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in repo.path.rglob("*") if p.is_file()}

    cwd = Path.cwd()
    before = snapshot()
    client = GitClient(repo.path)
    change, = ChangeDetector(client, base, head).detect_changes()
    assert change.diff.endswith("-base\n+head\n")
    assert client.get_source(head, "file") == "head\n"
    assert client.file_history(head, "file")
    ChangeDetector(client, "0" * 40, head).detect_changes()
    assert snapshot() == before
    assert Path.cwd() == cwd
