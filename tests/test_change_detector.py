import json
from pathlib import Path
import subprocess
import sys

import pytest

from change_detector import ChangeDetector
from git_client import GitClient, GitError
from models import ChangeType


@pytest.mark.parametrize(("repo", "width"), [("sha1", 40), ("sha256", 64)], indirect=["repo"])
def test_initial_and_empty_diffs(repo, width):
    repo.write("src/π file.py", b"one\ntwo\n")
    repo.write("empty", b"")
    head = repo.commit()
    client = GitClient(repo.path)
    detector = ChangeDetector(client, "0" * width, head[:12])
    assert detector.repository.head_sha == head
    assert len(head) == width
    empty, source = detector.detect_changes()
    assert empty.path == "empty" and empty.additions == empty.deletions == 0
    assert source.path == "src/π file.py"
    assert source.status == ChangeType.ADDED
    assert (source.additions, source.deletions) == (2, 0)
    assert source.diff.endswith("@@ -0,0 +1,2 @@\n+one\n+two\n")
    assert ChangeDetector(client, head, head).detect_changes() == []
    repo.write("empty", b"no longer empty\n")
    last = repo.commit()
    modified, = ChangeDetector(client, head[:10], last).detect_changes()
    assert modified.status == ChangeType.MODIFIED


def test_multiple_commits_exclude_reverted_intermediate_change(repo):
    repo.write("restored", b"original\n")
    repo.write("removed", b"remove me\n")
    a = repo.commit("A")
    repo.write("restored", b"temporary edit\n")
    b = repo.commit("B")
    repo.write("added", b"new file\n")
    repo.commit("C")
    repo.write("restored", b"original\n")
    (repo.path / "removed").unlink()
    d = repo.commit("D")
    client = GitClient(repo.path)
    intermediate, = ChangeDetector(client, a, b).detect_changes()
    assert intermediate.path == "restored"
    assert "+temporary edit" in intermediate.diff
    changes = ChangeDetector(client, a, d).detect_changes()
    assert [(c.path, c.status, c.additions, c.deletions) for c in changes] == [
        ("added", ChangeType.ADDED, 1, 0),
        ("removed", ChangeType.DELETED, 0, 1),
    ]


def test_divergence_compares_endpoints_directly(repo):
    repo.write("common", b"unchanged")
    common = repo.commit()
    repo.write("base-only", b"left\n")
    base = repo.commit()
    repo.git("checkout", "--detach", common)
    repo.write("head-only", b"right\n")
    head = repo.commit()
    changes = ChangeDetector(GitClient(repo.path), base, head).detect_changes()
    assert {c.path: c.status for c in changes} == {
        "base-only": ChangeType.DELETED, "head-only": ChangeType.ADDED,
    }


def test_rename_copy_binary_and_type_change(repo):
    repo.write("old name", b"rename me\n")
    repo.write("src", b"copy me\n")
    repo.write("kind", b"ordinary\n")
    repo.write("original.bin", b"abc\0def")
    base = repo.commit()
    (repo.path / "old name").rename(repo.path / "new λ")
    repo.write("copy", b"copy me\n")
    repo.write("added.bin", b"\0binary")
    repo.write("copied.bin", b"abc\0def")
    repo.write("legacy", b"\xff\n")
    repo.git("add", "-A")
    # Build a symlink in the index without requiring Windows symlink privileges.
    blob = repo.git("hash-object", "-w", "--stdin", data=b"src")
    repo.git("update-index", "--cacheinfo", f"120000,{blob},kind")
    head = repo.commit(staged=True)
    changes = ChangeDetector(GitClient(repo.path), base, head).detect_changes()
    by_path = {change.path: change for change in changes}
    rename = by_path["new λ"]
    assert rename.status == ChangeType.RENAMED
    assert rename.old_path == "old name" and "rename from old name" in rename.diff
    copy = by_path["copy"]
    assert copy.status == ChangeType.COPIED and copy.old_path == "src"
    assert copy.additions == copy.deletions == 0
    kind = by_path["kind"]
    assert kind.status == ChangeType.TYPE_CHANGED
    assert "-ordinary\n" in kind.diff and "+src\n" in kind.diff
    for name in ("added.bin", "copied.bin"):
        binary = by_path[name]
        assert binary.is_binary and binary.skip_reason == "Binary file"
        assert not binary.diff and binary.additions is binary.deletions is None
    assert by_path["legacy"].skip_reason == "Non-UTF-8 patch"


def test_submodule_pointer_is_reported(repo):
    repo.write("file", b"normal")
    base = repo.commit()
    repo.git("update-index", "--add", "--cacheinfo", f"160000,{base},vendor")
    head = repo.commit(staged=True)
    change, = ChangeDetector(GitClient(repo.path), base, head).detect_changes()
    assert change.path == "vendor"
    assert change.skip_reason == "Submodule pointer" and not change.diff


def test_context_and_whitespace_preserved(repo):
    content = b"0\r\n1\r\n2\r\n3\r\n4\r\n5\r\n6\r\n7\r\n8"
    repo.write("file", content)
    base = repo.commit()
    repo.write("file", content.replace(b"4", b"diff --git fake  \t"))
    head = repo.commit()
    detector = ChangeDetector(GitClient(repo.path), base, head)
    change, = detector.detect_changes()
    assert (change.additions, change.deletions) == (1, 1)
    assert "@@ -2,7 +2,7 @@" in change.diff
    assert change.diff.endswith(" 3\r\n-4\r\n+diff --git fake  \t\r\n 5\r\n 6\r\n 7\r\n")
    short, = detector.detect_changes(context_lines=0)
    assert "@@ -5 +5 @@" in short.diff
    assert short.diff.endswith("-4\r\n+diff --git fake  \t\r\n")
    with pytest.raises(ValueError):
        detector.detect_changes(context_lines=-1)


def test_preview_is_json_without_source_or_inference(repo):
    repo.write("file", b"private content\n")
    head = repo.commit("private message")
    command = [
        sys.executable, "-B", "-S", str(Path(__file__).parents[1] / "change_detector.py"),
        "--repo", str(repo.path), "--base", "0" * 40, "--head",
    ]
    result = subprocess.run([*command, head], capture_output=True, check=True)
    assert b"private" not in result.stdout
    preview = json.loads(result.stdout)
    assert preview["repository"]["head_sha"] == head
    assert preview["changes"][0]["status"] == "ADDED"
    assert "diff" not in preview["changes"][0]
    deleted = subprocess.run([*command, "0" * 40], capture_output=True)
    assert deleted.returncode != 0 and b"Branch deletion" in deleted.stderr


def test_malformed_output_never_becomes_an_empty_diff(repo, monkeypatch):
    repo.write("file", b"test")
    head = repo.commit()
    client = GitClient(repo.path)
    detector = ChangeDetector(client, "0" * 40, head)
    output = client.diff_tree(detector.repository)
    monkeypatch.setattr(client, "diff_tree", lambda *_: output.partition(b"\0\0")[0])
    with pytest.raises(GitError):
        detector.detect_changes()
