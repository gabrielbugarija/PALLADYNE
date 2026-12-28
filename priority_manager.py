"""Deterministic scoring of cumulative changes. Higher scores are packed first."""

from collections.abc import Iterable
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from exclusions import exclusion_reason
from models import ChangeType, FileChange, PrioritizedChange, Priority, RepositoryProfile


_SOURCE = {
    "Python": (".py", ".pyi"),
    "Node.js": (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"),
    "Maven": (".java", ".kt"),
    "Gradle": (".java", ".kt", ".gradle"),
    "Rust": (".rs",),
    "Go": (".go",),
    "Terraform": (".tf", ".tfvars", ".tf.json"),
}
_SIGNIFICANCE = {
    ChangeType.ADDED: 55,
    ChangeType.MODIFIED: 60,
    ChangeType.DELETED: 95,
    ChangeType.RENAMED: 40,
    ChangeType.COPIED: 30,
    ChangeType.TYPE_CHANGED: 100,
}


def priority_for(score: int) -> Priority:
    if type(score) is not int or not 0 <= score <= 100:
        raise ValueError("Priority score must be an integer from 0 to 100.")
    if score >= 80:
        return Priority.CRITICAL
    if score >= 60:
        return Priority.HIGH
    if score >= 30:
        return Priority.MEDIUM
    return Priority.LOW


def _importance(path: str, profile: RepositoryProfile) -> tuple[int, str]:
    # The highest matching customer rule wins, independent of YAML key order.
    matches = [(score, pattern) for pattern, score in profile.file_importance
               if fnmatchcase(path, pattern)]
    if matches:
        score, pattern = max(matches)
        return score, f"{profile.policy_source} rule {pattern}"

    file = PurePosixPath(path.casefold())
    if file.name in {"palladyne.yaml", ".gitattributes"}:
        return 100, "review configuration"
    if file.parts[:2] == (".github", "workflows") or file.name.startswith("dockerfile"):
        return 90, "automation or deployment"
    if file.name in {"pyproject.toml", "requirements.txt", "package.json", "pom.xml",
                     "build.gradle", "build.gradle.kts", "cargo.toml", "go.mod"}:
        return 85, "dependency manifest"
    if file.suffix in {".md", ".rst"} or "docs" in file.parts:
        return 10, "documentation"
    if "tests" in file.parts or file.name.startswith("test_"):
        return 40, "test"
    if {"auth", "security", "permissions", "migrations"} & {*file.parts, file.stem}:
        return 100, "access control or migration"
    for technology in profile.base_technologies:
        if file.name.endswith(_SOURCE.get(technology, ())):
            return 80, f"{technology} source"
    return 50, "default"


def _score(change: FileChange, profile: RepositoryProfile) -> PrioritizedChange:
    if reason := exclusion_reason(change, profile.exclude, source=profile.policy_source):
        # Keep a metadata record for every exclusion, without retaining its patch.
        excluded = replace(change, diff="", skip_reason=reason)
        return PrioritizedChange(excluded, 0, Priority.LOW, (reason,))

    importance, rule = _importance(change.path, profile)
    if change.old_path:
        importance, rule = max((importance, rule), _importance(change.old_path, profile))
    significance = _SIGNIFICANCE[change.status]
    lines = (change.additions or 0) + (change.deletions or 0)
    magnitude = min(100, max(0, lines))  # Linear up to 100 changed lines.
    weights = profile.weights
    score = round(
        importance * weights.importance
        + significance * weights.significance
        + magnitude * weights.magnitude
    )
    reasons = (
        f"Importance {importance} ({rule}, weight {weights.importance:g})",
        f"Significance {significance} ({change.status.name}, weight {weights.significance:g})",
        f"Magnitude {magnitude} ({lines} changed lines, weight {weights.magnitude:g})",
    )
    return PrioritizedChange(change, score, priority_for(score), reasons)


def prioritize_changes(
    changes: Iterable[FileChange], profile: RepositoryProfile = RepositoryProfile(),
) -> list[PrioritizedChange]:
    """Retain exclusions and all priority levels, breaking ties by Git path."""
    return sorted(
        (_score(change, profile) for change in changes),
        key=lambda item: (-item.score, item.change.path, item.change.old_path or ""),
    )
