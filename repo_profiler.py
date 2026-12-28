"""Detect technologies at Git snapshots and load policy only from the trusted base."""

from collections.abc import Iterable
from pathlib import PurePosixPath

import yaml

from exclusions import mandatory_exclusion
from git_client import GitClient
from models import PriorityWeights, RepositoryMetadata, RepositoryProfile


_MANIFESTS = {
    "package.json": "Node.js",
    "pyproject.toml": "Python",
    "requirements.txt": "Python",
    "pom.xml": "Maven",
    "build.gradle": "Gradle",
    "build.gradle.kts": "Gradle",
    "cargo.toml": "Rust",
    "go.mod": "Go",
    "dockerfile": "Docker",
}
_CONFIG = "palladyne.yaml"


def detect_technologies(paths: Iterable[str]) -> tuple[str, ...]:
    found = set()
    for path in paths:
        if mandatory_exclusion(path):
            continue
        file = PurePosixPath(path.casefold())
        if technology := _MANIFESTS.get(file.name):
            found.add(technology)
        if file.name.startswith("dockerfile."):
            found.add("Docker")
        if file.name.endswith((".tf", ".tf.json", ".tfvars")):
            found.add("Terraform")
        if file.parts[:2] == (".github", "workflows") and file.suffix in (".yaml", ".yml"):
            found.add("GitHub Actions")
    return tuple(sorted(found))


class _PolicyLoader(yaml.SafeLoader):
    """Reject silent key replacement and recursive or shared YAML structures."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML aliases are unsupported in palladyne.yaml.")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value) or any(type(k) is not str for k in mapping):
            raise ValueError("Configuration keys must be unique strings.")
        return mapping


def _pattern(value: object) -> str:
    if (not isinstance(value, str) or not value.strip()
            or value.startswith(("!", "/")) or "\\" in value or "\0" in value):
        raise ValueError("Expected a non-empty repository-relative glob.")
    return value


def parse_profile(text: str) -> RepositoryProfile:
    """Parse fractional weights, path importance scores and additive exclusions."""
    if len(text) > 65536:
        raise ValueError("palladyne.yaml exceeds 65536 characters.")
    try:
        data = yaml.load(text, Loader=_PolicyLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("Invalid palladyne.yaml.") from exc
    if not isinstance(data, dict) or data.keys() - {"weights", "file_importance", "exclude"}:
        raise ValueError("Expected weights, file_importance or exclude in palladyne.yaml.")

    weights = PriorityWeights()
    if "weights" in data:
        raw = data["weights"]
        if not isinstance(raw, dict) or set(raw) != {"importance", "significance", "magnitude"}:
            raise ValueError("Provide importance, significance and magnitude weights.")
        weights = PriorityWeights(**raw)

    rules = data.get("file_importance", {})
    if not isinstance(rules, dict):
        raise ValueError("file_importance must map patterns to scores.")
    for pattern, score in rules.items():
        _pattern(pattern)
        if type(score) is not int or not 0 <= score <= 100:
            raise ValueError("File importance must be an integer from 0 to 100.")

    excluded = data.get("exclude", [])
    if not isinstance(excluded, list):
        raise ValueError("exclude must be a list of patterns.")
    return RepositoryProfile(
        weights=weights,
        file_importance=tuple(rules.items()),
        exclude=tuple(_pattern(pattern) for pattern in excluded),
    )


def profile_repository(
    client: GitClient, repository: RepositoryMetadata, *, policy_revision: str | None = None,
) -> RepositoryProfile:
    """Use one trusted snapshot for rules and scoring. Default to the comparison base."""
    head = client.list_files(repository.head_sha)
    if policy_revision is None:
        policy_revision = repository.base_sha if repository.base_sha.strip("0") else None
    base = client.list_files(policy_revision) if policy_revision is not None else []
    policy = RepositoryProfile()
    if policy_revision is not None and _CONFIG in base:
        policy = parse_profile(client.get_source(policy_revision, _CONFIG))
    return RepositoryProfile(
        technologies=detect_technologies(head),
        base_technologies=detect_technologies(base),
        weights=policy.weights,
        file_importance=policy.file_importance,
        exclude=policy.exclude,
        policy_source="trusted" if policy_revision and policy_revision != repository.base_sha else "base",
    )
