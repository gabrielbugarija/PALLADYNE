from dataclasses import replace

import pytest

from exclusions import exclusion_reason
from models import ChangeType, FileChange, Priority, RepositoryProfile
from priority_manager import prioritize_changes, priority_for
from repo_profiler import parse_profile


def change(path, **kwargs):
    file = FileChange(path, None, ChangeType.MODIFIED, "+text\n", 1, 0, False, None)
    return replace(file, **kwargs)


@pytest.mark.parametrize(("score", "expected"), [
    (0, Priority.LOW), (29, Priority.LOW), (30, Priority.MEDIUM),
    (59, Priority.MEDIUM), (60, Priority.HIGH), (79, Priority.HIGH),
    (80, Priority.CRITICAL), (100, Priority.CRITICAL),
])
def test_thresholds(score, expected):
    assert priority_for(score) == expected


def test_normalized_explainable_scores_and_ties():
    files = [
        change("z.md"), change("auth.py", additions=200, status=ChangeType.TYPE_CHANGED),
        change("normal", additions=4, deletions=6), change("a.md"),
    ]
    ranked = prioritize_changes(files)
    assert ranked == prioritize_changes(reversed(files))
    assert [(item.change.path, item.score) for item in ranked] == [
        ("auth.py", 100), ("normal", 46), ("a.md", 28), ("z.md", 28),
    ]
    assert all(len(item.reasons) == 3 for item in ranked)
    assert ranked[-1].priority == Priority.LOW


def test_profile_then_customer_overrides_and_rename_importance():
    file = change("src/main.py")
    profile = RepositoryProfile(base_technologies=("Python",))
    assert prioritize_changes([file], profile)[0].score > prioritize_changes([file])[0].score
    policy = parse_profile("""
weights: {importance: 1.0, significance: 0, magnitude: 0}
file_importance: {'*.py': 10, 'src/*': 25}
""")
    profile = replace(policy, base_technologies=("Python",))
    assert prioritize_changes([file], profile)[0].score == 25
    renamed = change("src/new.py", old_path="auth.py", status=ChangeType.RENAMED)
    assert prioritize_changes([renamed])[0].score > prioritize_changes([file])[0].score


@pytest.mark.parametrize("path", [
    ".env", "nested/.ENV.local", "Production.env", "a/.venv/site.py", "env/bin/python",
    "venv/pyvenv.cfg", "__pycache__/file", ".cache/data", "lib/pkg.pyc",
    "secret.PEM", "nested/.aws/config", ".ssh/id_rsa", "a/.pytest_cache/file",
])
def test_mandatory_exclusions_apply_at_either_endpoint(path):
    assert exclusion_reason(change(path, status=ChangeType.DELETED))
    for status in (ChangeType.RENAMED, ChangeType.COPIED):
        assert exclusion_reason(change(path, old_path="plain", status=status))
        assert exclusion_reason(change("plain", old_path=path, status=status))
    assert not exclusion_reason(change(".env.example"))


def test_exclusions_only_add_to_mandatory_rules():
    profile = parse_profile("exclude: ['generated/*']")
    changes = [
        change("new", old_path="generated/src", status=ChangeType.COPIED),
        change("generated/output"), change("secret.key"),
        change("file", is_binary=True), change("other", skip_reason="Unsupported"),
    ]
    ranked = prioritize_changes(changes, profile)
    assert len(ranked) == len(changes)
    assert all(item.change.skip_reason and item.change.diff == "" for item in ranked)
