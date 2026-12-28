"""Shared Git, priority and batch records."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isclose


@dataclass(frozen=True, slots=True)
class RepositoryMetadata:
    name: str
    root_path: str
    branch: str | None
    base_sha: str
    head_sha: str
    is_shallow: bool


@dataclass(frozen=True, slots=True)
class CommitMetadata:
    sha: str
    author: str
    timestamp: str  # ISO 8601 author date, including its original offset
    message: str


class ChangeType(StrEnum):
    ADDED = "A"
    MODIFIED = "M"
    DELETED = "D"
    RENAMED = "R"
    COPIED = "C"
    TYPE_CHANGED = "T"


@dataclass(frozen=True, slots=True)
class FileChange:
    path: str
    old_path: str | None
    status: ChangeType
    diff: str
    additions: int | None
    deletions: int | None
    is_binary: bool
    skip_reason: str | None


@dataclass(frozen=True, slots=True)
class PriorityWeights:
    importance: float = 0.4
    significance: float = 0.4
    magnitude: float = 0.2

    def __post_init__(self) -> None:
        weights = (self.importance, self.significance, self.magnitude)
        if any(type(w) not in (int, float) or not 0 <= w <= 1 for w in weights):
            raise ValueError("Weights must be numbers between 0 and 1.")
        if not isclose(sum(weights), 1):
            raise ValueError("Weights must sum to 1.")


@dataclass(frozen=True, slots=True)
class RepositoryProfile:
    technologies: tuple[str, ...] = ()
    base_technologies: tuple[str, ...] = ()
    weights: PriorityWeights = PriorityWeights()
    file_importance: tuple[tuple[str, int], ...] = ()
    exclude: tuple[str, ...] = ()
    policy_source: str = "base"


class Priority(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass(frozen=True, slots=True)
class PrioritizedChange:
    change: FileChange
    score: int
    priority: Priority
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FilePart:
    path: str
    diff: str
    prefix: str
    start: int = 0
    priority: Priority | None = None
    score: int | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReviewBatch:
    parts: tuple[FilePart, ...]
    text: str
    remaining_tokens: int


@dataclass(frozen=True, slots=True)
class Fragment:
    """Half-open character range in the original diff."""

    path: str
    start: int
    end: int
    reason: str | None = None


@dataclass(slots=True)
class BatchCoverage:
    """Delivery to batches only. No inference or successful review is implied."""

    emitted: list[Fragment] = field(default_factory=list)
    blocked: list[Fragment] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)
    exhausted: bool = False

    @property
    def complete(self) -> bool:
        return self.exhausted and not self.blocked


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFORMATIONAL = "INFORMATIONAL"


@dataclass(frozen=True, slots=True)
class Finding:
    """A model observation, with no authority to establish verification."""

    file: str
    line: int
    severity: Severity
    category: str
    title: str
    description: str
    evidence: str
    recommendation: str


@dataclass(frozen=True, slots=True)
class LinkedObservation:
    file: str
    observation: str


@dataclass(frozen=True, slots=True)
class BatchResult:
    findings: tuple[Finding, ...]
    linked_observations: tuple[LinkedObservation, ...]


@dataclass(frozen=True, slots=True)
class Attempt:
    batch: int
    number: int
    estimated_prompt_tokens: int
    prompt_eval_count: int | None
    eval_count: int | None
    error: str | None


@dataclass(slots=True)
class ReviewState:
    review_id: str
    repository: RepositoryMetadata
    policy_sha: str | None
    model: str | None
    prioritized_changes: list[PrioritizedChange]
    delivery: BatchCoverage = field(default_factory=BatchCoverage)
    reviewed_fragments: list[Fragment] = field(default_factory=list)
    failed_fragments: list[Fragment] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    linked_observations: list[LinkedObservation] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    duration_seconds: float = 0.0

    @property
    def estimated_input_tokens(self) -> int:
        return sum(a.estimated_prompt_tokens for a in self.attempts)

    @property
    def input_tokens(self) -> int:
        return sum(a.prompt_eval_count or 0 for a in self.attempts)

    @property
    def output_tokens(self) -> int:
        return sum(a.eval_count or 0 for a in self.attempts)

    @property
    def fully_reviewed_files(self) -> set[str]:
        """Check individual ranges independently of the delivery ledger."""
        expected = {p.change.path: len(p.change.diff) for p in self.prioritized_changes
                    if not p.change.skip_reason}
        incomplete = {f.path for f in self.failed_fragments + self.delivery.blocked}
        ends = {}
        for fragment in self.reviewed_fragments:
            if (fragment.start != ends.get(fragment.path, 0) or fragment.end <= fragment.start
                    or fragment.reason is not None):
                incomplete.add(fragment.path)
            ends[fragment.path] = fragment.end
        return {path for path, length in expected.items() if ends.get(path) == length} - incomplete

    @property
    def review_complete(self) -> bool:
        if not self.delivery.complete or self.failed_fragments:
            return False
        if self.reviewed_fragments != self.delivery.emitted:
            return False
        eligible = {p.change.path for p in self.prioritized_changes if not p.change.skip_reason}
        if eligible and not self.attempts:
            return False
        last_attempts = {attempt.batch: attempt for attempt in self.attempts}
        return (
            all(a.error is None for a in last_attempts.values())
            and all(part.path in eligible for part in self.reviewed_fragments)
            and self.fully_reviewed_files == eligible
        )
