"""Only deterministic policy can set the review outcome or the CI exit code."""

from dataclasses import dataclass
from enum import StrEnum

from models import Finding, ReviewState, Severity


class PolicyMode(StrEnum):
    ADVISORY = "advisory"
    HYBRID = "hybrid"


class Outcome(StrEnum):
    PASS = "PASS"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    FAIL = "FAIL"
    INCOMPLETE = "INCOMPLETE"


@dataclass(frozen=True, slots=True)
class Decision:
    mode: PolicyMode
    threshold: Severity
    outcome: Outcome
    exit_code: int
    reason: str


def evaluate_policy(
    state: ReviewState, mode: PolicyMode = PolicyMode.ADVISORY,
    threshold: Severity = Severity.HIGH, *,
    independently_verified: frozenset[Finding] = frozenset(),
) -> Decision:
    """The trusted verifier input is intentionally empty in MK I.

    Model output cannot populate it. Enforce coverage before evaluating findings.
    """
    mode = PolicyMode(mode)
    threshold = Severity(threshold)

    def decide(outcome: Outcome, code: int, reason: str) -> Decision:
        return Decision(mode, threshold, outcome, code, reason)

    if not state.review_complete:
        if state.failed_fragments and state.attempts and not state.reviewed_fragments:
            return decide(Outcome.INCOMPLETE, 3, "No batch received a valid inference result.")
        return decide(Outcome.INCOMPLETE, 4, "Required review coverage is incomplete.")

    if mode == PolicyMode.HYBRID:
        levels = list(Severity)  # Highest severity first, unrelated to scheduling priority.
        blocking = set(levels[:levels.index(threshold) + 1])
        significant = [finding for finding in state.findings if finding.severity in blocking]
        if any(finding in independently_verified for finding in significant):
            return decide(Outcome.FAIL, 1, "Independently verified defect at blocking severity.")
        if significant:
            return decide(Outcome.REVIEW_REQUIRED, 1, "Unverified finding requires approval.")

    if any(attempt.error for attempt in state.attempts):
        return decide(Outcome.PASS, 0, "All retried batches validated. See attempt history.")
    if state.findings:
        return decide(Outcome.PASS, 0, "Review complete with non-blocking findings.")
    return decide(Outcome.PASS, 0, "Review complete with no findings.")
